"""SQLite persistence layer with per-role/hospital scoping and demo sandbox seed."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SAMPLE_DISCHARGE_NOTES: list[dict[str, str]] = [
    {
        "id": "appendectomy",
        "title": "Post-Appendectomy (Surgical Recovery)",
        "category": "Surgery",
        "note": (
            "DISCHARGE SUMMARY - Laparoscopic Appendectomy (Uncomplicated)\n"
            "Procedure: Laparoscopic appendectomy under general anesthesia 24h ago. "
            "Three trocar incisions closed with absorbable sutures and Dermabond.\n"
            "Medications:\n"
            "- Amoxicillin-Clavulanate 875 mg / 125 mg PO BID x 7 days (take with meals)\n"
            "- Acetaminophen 650 mg PO q6h PRN pain (max 3000 mg/24h)\n"
            "- Ibuprofen 400 mg PO q6h PRN pain alternating w/ acetaminophen (take with food)\n"
            "- Docusate sodium 100 mg PO BID while using analgesics\n"
            "Wound Care & Activity: Keep incisions clean and dry for 48h, then gentle shower "
            "and pat dry. Do not submerge (bath/pool) for 14 days. No lifting >10 lbs for 2 weeks. "
            "Ambulate q2h while awake to prevent DVT.\n"
            "Diet: Advance from clear liquids to soft low-residue diet as tolerated; hydrate well.\n"
            "Return Precautions: T > 100.4 F (38.0 C), spreading peri-incisional erythema, purulent "
            "drainage, worsening RLQ/abdominal pain, intractable N/V, or rash/diarrhea (ADR/C. diff).\n"
            "Follow-up: General Surgery clinic POD 14 for wound check."
        ),
    },
    {
        "id": "heart_failure",
        "title": "Congestive Heart Failure (Chronic Care)",
        "category": "Cardiology",
        "note": (
            "DISCHARGE SUMMARY - Acute Decompensated HFpEF\n"
            "Course: Admitted for dyspnea and bilateral lower extremity edema; diuresed to dry "
            "weight of 74.2 kg (163.6 lbs). Clinically euvolemic at discharge.\n"
            "Medications:\n"
            "- Furosemide 40 mg PO QAM (loop diuretic; monitor daily weights and orthostasis)\n"
            "- Lisinopril 10 mg PO daily (watch for dry cough, dizziness, hyperkalemia)\n"
            "- Metoprolol succinate 25 mg PO daily (hold if HR < 55 bpm or SBP < 95 mmHg)\n"
            "- Potassium chloride 10 mEq PO daily with food\n"
            "Daily Monitoring: Weigh every morning after voiding, before breakfast, same clothes. "
            "Strict sodium restriction <2000 mg/day and fluid restriction 1.5-2.0 L/day.\n"
            "Activity: Light walking as tolerated with frequent rest breaks; elevate legs when seated.\n"
            "Return Precautions: Weight gain >= 2 lbs (0.9 kg) in 24h or >= 5 lbs in 1 week, "
            "increasing ankle/abdominal swelling, orthopnea/paroxysmal nocturnal dyspnea, "
            "syncope, chest pressure, or resting SpO2 < 92%.\n"
            "Follow-up: Cardiology/PCP visit within 7 days with BMP/renal panel."
        ),
    },
]

DEMO_PASSWORD = "DemoPass123!"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_next_hourly_checkin_at(
    alert_status: str | None, last_timestamp_iso: str | None
) -> str | None:
    if alert_status != "OPEN" or not last_timestamp_iso:
        return None
    from datetime import timedelta

    try:
        dt = datetime.fromisoformat(last_timestamp_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (dt + timedelta(hours=1)).isoformat()
    except Exception:
        return None


def compute_alert_sla_status(
    alert_status: str | None,
    risk_level: str | None,
    created_at_iso: str | None,
    hourly_updates: list[dict[str, Any]] | None = None,
    *,
    high_sla_minutes: int = 30,
) -> tuple[bool, int]:
    """Return (sla_overdue, age_minutes) for alert escalation & on-call coverage."""
    age_minutes = 0
    if created_at_iso:
        try:
            dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_minutes = max(
                0, int((datetime.now(timezone.utc) - dt).total_seconds() // 60)
            )
        except Exception:
            age_minutes = 0
    if alert_status != "OPEN":
        return False, age_minutes
    has_worsening = any(
        u.get("trend") == "WORSE" or bool(u.get("emergency_warning"))
        for u in (hourly_updates or [])
    )
    sla_overdue = has_worsening or (
        str(risk_level or "").upper() == "HIGH" and age_minutes >= high_sla_minutes
    )
    return sla_overdue, age_minutes


def hash_local_password(password: str, salt: bytes | None = None) -> str:
    raw_salt = salt or os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=raw_salt,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return f"{raw_salt.hex()}:{digest.hex()}"


def verify_local_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash or ":" not in stored_hash:
        return False
    try:
        salt_hex, expected_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        computed = hash_local_password(password, salt=salt).split(":", 1)[1]
        return hmac.compare_digest(computed, expected_hex)
    except ValueError:
        return False


def generate_care_code(prefix: str) -> str:
    token = secrets.token_hex(3).upper()
    return f"{prefix}-{token}"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def normalize_string_list(items: list[str] | None) -> list[str]:
    if not items:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        cleaned = str(raw).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            out.append(cleaned)
    return out


def default_safety_profile() -> dict[str, Any]:
    return {
        "allergies": [],
        "home_medications": [],
        "chronic_conditions": [],
        "guardian_name": None,
        "guardian_relationship": None,
        "guardian_contact": None,
        "patient_confirmed_at": None,
        "updated_by": None,
        "updated_at": None,
    }


def normalize_safety_profile(raw: Any) -> dict[str, Any]:
    base = default_safety_profile()
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except Exception:
            raw = {}
    if not isinstance(raw, dict):
        return base
    base["allergies"] = normalize_string_list(raw.get("allergies"))
    base["home_medications"] = normalize_string_list(raw.get("home_medications"))
    base["chronic_conditions"] = normalize_string_list(raw.get("chronic_conditions"))
    base["guardian_name"] = (raw.get("guardian_name") or "").strip() or None
    base["guardian_relationship"] = (raw.get("guardian_relationship") or "").strip() or None
    base["guardian_contact"] = (raw.get("guardian_contact") or "").strip() or None
    base["patient_confirmed_at"] = raw.get("patient_confirmed_at")
    base["updated_by"] = raw.get("updated_by")
    base["updated_at"] = raw.get("updated_at")
    return base


def build_reminders_for_milestones(
    *,
    patient_id: str,
    care_plan_id: str,
    milestones: list[dict[str, Any]],
    safety_profile: dict[str, Any],
    diagnosis_plain: str,
    now: str,
) -> list[dict[str, Any]]:
    reminders: list[dict[str, Any]] = []
    guardian_name = safety_profile.get("guardian_name")
    guardian_rel = safety_profile.get("guardian_relationship") or "Guardian"
    guardian_contact = safety_profile.get("guardian_contact")
    for m in milestones:
        day = int(m["day_number"])
        title = m["title"]
        reminders.append(
            {
                "id": new_id("rem"),
                "patient_id": patient_id,
                "care_plan_id": care_plan_id,
                "day_number": day,
                "recipient_type": "PATIENT",
                "recipient_label": "Patient",
                "title": f"Day {day}: {title}",
                "message": f"Reminder to complete your Day {day} follow-up check-in for {diagnosis_plain}: {m['focus']}",
                "status": "SCHEDULED",
                "sent_at": None,
                "created_at": now,
            }
        )
        if guardian_name or guardian_contact:
            g_label = f"{guardian_name or 'Guardian'} ({guardian_rel})"
            if guardian_contact:
                g_label += f" · {guardian_contact}"
            reminders.append(
                {
                    "id": new_id("rem"),
                    "patient_id": patient_id,
                    "care_plan_id": care_plan_id,
                    "day_number": day,
                    "recipient_type": "GUARDIAN",
                    "recipient_label": g_label,
                    "title": f"Guardian Reminder · Day {day}: {title}",
                    "message": f"Please help check in on Day {day} ({diagnosis_plain}) and confirm medications and warning signs.",
                    "status": "SCHEDULED",
                    "sent_at": None,
                    "created_at": now,
                }
            )
    return reminders


class Store:
    """Thread-safe SQLite repository with hospital/clinician/patient isolation."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hospitals (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                care_code TEXT UNIQUE NOT NULL,
                byo_shared_admin_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                local_password_hash TEXT,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                hospital_id TEXT,
                care_code TEXT UNIQUE,
                assigned_clinician_id TEXT,
                account_status TEXT NOT NULL DEFAULT 'ACTIVE',
                invite_code TEXT,
                preferred_language TEXT NOT NULL DEFAULT 'English',
                safety_profile_json TEXT NOT NULL DEFAULT '{}',
                episode_status TEXT NOT NULL DEFAULT 'MONITORING',
                discharged_at TEXT,
                reopen_until TEXT,
                discharge_summary_note TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                credits_used INTEGER NOT NULL DEFAULT 0,
                byo_enabled INTEGER NOT NULL DEFAULT 0,
                byo_masked_hint TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (hospital_id) REFERENCES hospitals(id)
            );

            CREATE TABLE IF NOT EXISTS care_plans (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                hospital_id TEXT,
                clinician_id TEXT,
                raw_note TEXT NOT NULL,
                structured_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PUBLISHED',
                version_number INTEGER NOT NULL DEFAULT 1,
                preferred_language TEXT NOT NULL DEFAULT 'English',
                approved_by TEXT,
                approved_by_name TEXT,
                approved_at TEXT,
                safety_acknowledged INTEGER NOT NULL DEFAULT 0,
                safety_acknowledged_by TEXT,
                safety_acknowledged_at TEXT,
                safety_ack_note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS milestones (
                id TEXT PRIMARY KEY,
                care_plan_id TEXT NOT NULL,
                patient_id TEXT NOT NULL,
                day_number INTEGER NOT NULL,
                title TEXT NOT NULL,
                focus TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (care_plan_id) REFERENCES care_plans(id)
            );

            CREATE TABLE IF NOT EXISTS checkins (
                id TEXT PRIMARY KEY,
                care_plan_id TEXT NOT NULL,
                patient_id TEXT NOT NULL,
                day_number INTEGER NOT NULL,
                meds_json TEXT NOT NULL,
                symptoms_text TEXT NOT NULL,
                had_image INTEGER NOT NULL DEFAULT 0,
                triage_json TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (care_plan_id) REFERENCES care_plans(id)
            );

            CREATE TABLE IF NOT EXISTS clinician_alerts (
                id TEXT PRIMARY KEY,
                checkin_id TEXT NOT NULL,
                patient_id TEXT NOT NULL,
                clinician_id TEXT,
                hospital_id TEXT,
                risk_level TEXT NOT NULL,
                sbar_summary TEXT NOT NULL,
                detected_signals_json TEXT NOT NULL,
                fhir_json TEXT NOT NULL,
                status TEXT NOT NULL,
                acknowledged_by TEXT,
                acknowledged_by_name TEXT,
                ack_note TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (checkin_id) REFERENCES checkins(id),
                FOREIGN KEY (patient_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS usage_ledger (
                scope_key TEXT PRIMARY KEY,
                calls_used INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                care_plan_id TEXT NOT NULL,
                day_number INTEGER NOT NULL,
                recipient_type TEXT NOT NULL,
                recipient_label TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'SCHEDULED',
                sent_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES users(id),
                FOREIGN KEY (care_plan_id) REFERENCES care_plans(id)
            );

            CREATE TABLE IF NOT EXISTS hourly_updates (
                id TEXT PRIMARY KEY,
                alert_id TEXT NOT NULL,
                patient_id TEXT NOT NULL,
                hour_index INTEGER NOT NULL,
                trend TEXT NOT NULL,
                status_note TEXT NOT NULL,
                temperature TEXT,
                pain_level INTEGER,
                guidance_json TEXT NOT NULL,
                emergency_warning INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES clinician_alerts(id),
                FOREIGN KEY (patient_id) REFERENCES users(id)
            );

            CREATE INDEX IF NOT EXISTS idx_hourly_updates_alert_id
            ON hourly_updates(alert_id);

            CREATE TABLE IF NOT EXISTS pending_labs (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                care_plan_id TEXT NOT NULL,
                name TEXT NOT NULL,
                due_window TEXT NOT NULL,
                purpose TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                result_note TEXT,
                updated_by TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES users(id),
                FOREIGN KEY (care_plan_id) REFERENCES care_plans(id)
            );

            CREATE INDEX IF NOT EXISTS idx_pending_labs_patient_id
            ON pending_labs(patient_id);

            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                care_plan_id TEXT,
                sender TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES users(id)
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_patient_id
            ON chat_messages(patient_id);

            CREATE TABLE IF NOT EXISTS med_safety_checks (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                query_text TEXT NOT NULL,
                had_photo INTEGER NOT NULL DEFAULT 0,
                verdict TEXT NOT NULL,
                identified_item TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES users(id)
            );

            CREATE INDEX IF NOT EXISTS idx_med_safety_checks_patient_id
            ON med_safety_checks(patient_id);

            CREATE TABLE IF NOT EXISTS phi_audit_logs (
                id TEXT PRIMARY KEY,
                actor_id TEXT,
                actor_role TEXT NOT NULL,
                hospital_id TEXT,
                action TEXT NOT NULL,
                resource_type TEXT NOT NULL,
                resource_id TEXT,
                patient_id TEXT,
                ip_hash TEXT NOT NULL,
                outcome TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_phi_audit_logs_hospital_created
            ON phi_audit_logs(hospital_id, created_at);

            CREATE INDEX IF NOT EXISTS idx_phi_audit_logs_actor
            ON phi_audit_logs(actor_id, created_at);
            """
        )
        # Safe idempotent migration for pre-existing SQLite databases
        hosp_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(hospitals)").fetchall()
        }
        if "byo_shared_admin_id" not in hosp_cols:
            self._conn.execute(
                "ALTER TABLE hospitals ADD COLUMN byo_shared_admin_id TEXT"
            )

        existing_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "account_status" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN account_status TEXT NOT NULL DEFAULT 'ACTIVE'"
            )
        if "invite_code" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN invite_code TEXT"
            )
        if "preferred_language" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN preferred_language TEXT NOT NULL DEFAULT 'English'"
            )
        if "safety_profile_json" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN safety_profile_json TEXT NOT NULL DEFAULT '{}'"
            )
        if "episode_status" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN episode_status TEXT NOT NULL DEFAULT 'MONITORING'"
            )
        if "discharged_at" not in existing_cols:
            self._conn.execute("ALTER TABLE users ADD COLUMN discharged_at TEXT")
        if "reopen_until" not in existing_cols:
            self._conn.execute("ALTER TABLE users ADD COLUMN reopen_until TEXT")
        if "discharge_summary_note" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN discharge_summary_note TEXT"
            )
        if "med_pickup_status" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN med_pickup_status TEXT NOT NULL DEFAULT 'UNKNOWN'"
            )
        if "med_pickup_note" not in existing_cols:
            self._conn.execute("ALTER TABLE users ADD COLUMN med_pickup_note TEXT")
        if "med_pickup_updated_at" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN med_pickup_updated_at TEXT"
            )
        if "teach_back_completed_at" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE users ADD COLUMN teach_back_completed_at TEXT"
            )
        if "teach_back_score" not in existing_cols:
            self._conn.execute("ALTER TABLE users ADD COLUMN teach_back_score TEXT")

        plan_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(care_plans)").fetchall()
        }
        if "status" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN status TEXT NOT NULL DEFAULT 'PUBLISHED'"
            )
        if "version_number" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN version_number INTEGER NOT NULL DEFAULT 1"
            )
        if "preferred_language" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN preferred_language TEXT NOT NULL DEFAULT 'English'"
            )
        if "approved_by" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN approved_by TEXT"
            )
        if "approved_by_name" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN approved_by_name TEXT"
            )
        if "approved_at" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN approved_at TEXT"
            )
        if "safety_acknowledged" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN safety_acknowledged INTEGER NOT NULL DEFAULT 0"
            )
        if "safety_acknowledged_by" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN safety_acknowledged_by TEXT"
            )
        if "safety_acknowledged_at" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN safety_acknowledged_at TEXT"
            )
        if "safety_ack_note" not in plan_cols:
            self._conn.execute(
                "ALTER TABLE care_plans ADD COLUMN safety_ack_note TEXT"
            )

        alert_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(clinician_alerts)").fetchall()
        }
        if "severity_score" not in alert_cols:
            self._conn.execute(
                "ALTER TABLE clinician_alerts ADD COLUMN severity_score INTEGER NOT NULL DEFAULT 50"
            )
        if "priority_tier" not in alert_cols:
            self._conn.execute(
                "ALTER TABLE clinician_alerts ADD COLUMN priority_tier TEXT NOT NULL DEFAULT 'P2_URGENT'"
            )
        if "severity_factors_json" not in alert_cols:
            self._conn.execute(
                "ALTER TABLE clinician_alerts ADD COLUMN severity_factors_json TEXT NOT NULL DEFAULT '[]'"
            )

        self._conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_invite_code
            ON users(invite_code)
            WHERE invite_code IS NOT NULL
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------

    def count_users(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def seed_demo_sandbox(self) -> None:
        with self._lock:
            if self.count_users() > 0:
                return

            now = utc_now_iso()
            pw_hash = hash_local_password(DEMO_PASSWORD)

            hosp_id = "hosp_metro_01"
            self._conn.execute(
                "INSERT INTO hospitals (id, name, care_code, created_at) VALUES (?, ?, ?, ?)",
                (hosp_id, "Metro Care Hospital", "HOSP-METRO1", now),
            )

            users = [
                (
                    "usr_hosp_admin_1",
                    "admin@metrohospital.demo",
                    pw_hash,
                    "Jordan Reyes (Hospital Admin)",
                    "hospital_admin",
                    hosp_id,
                    None,
                    None,
                ),
                (
                    "usr_hosp_doc_1",
                    "dr.patel@metrohospital.demo",
                    pw_hash,
                    "Dr. Priya Patel",
                    "hospital_clinician",
                    hosp_id,
                    None,
                    None,
                ),
                (
                    "usr_hosp_doc_2",
                    "dr.chen@metrohospital.demo",
                    pw_hash,
                    "Dr. Marcus Chen",
                    "hospital_clinician",
                    hosp_id,
                    None,
                    None,
                ),
                (
                    "usr_direct_doc_1",
                    "dr.sharma@clinic.demo",
                    pw_hash,
                    "Dr. Rohan Sharma",
                    "direct_clinician",
                    None,
                    "DR-SHARMA1",
                    None,
                ),
                (
                    "usr_patient_alex",
                    "alex.patient@demo.local",
                    pw_hash,
                    "Alex Rivera",
                    "patient",
                    hosp_id,
                    None,
                    "usr_hosp_doc_1",
                ),
                (
                    "usr_patient_maya",
                    "maya.patient@demo.local",
                    pw_hash,
                    "Maya Lin",
                    "patient",
                    hosp_id,
                    None,
                    "usr_hosp_doc_2",
                ),
                (
                    "usr_patient_sam",
                    "sam.patient@demo.local",
                    pw_hash,
                    "Samira Khan",
                    "patient",
                    None,
                    None,
                    "usr_direct_doc_1",
                ),
            ]
            self._conn.executemany(
                """
                INSERT INTO users (
                    id, email, local_password_hash, full_name, role,
                    hospital_id, care_code, assigned_clinician_id,
                    account_status, invite_code,
                    is_active, credits_used, byo_enabled, byo_masked_hint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', NULL, 1, 0, 0, NULL, ?)
                """,
                [(*u, now) for u in users],
            )
            # Pre-seeded pending patient to demo initial-code activation
            self._conn.execute(
                """
                INSERT INTO users (
                    id, email, local_password_hash, full_name, role,
                    hospital_id, care_code, assigned_clinician_id,
                    account_status, invite_code,
                    is_active, credits_used, byo_enabled, byo_masked_hint, created_at
                ) VALUES (?, ?, NULL, ?, 'patient', NULL, NULL, ?, 'PENDING', ?, 1, 0, 0, NULL, ?)
                """,
                (
                    "usr_patient_pending_demo",
                    "pending_usr_patient_pending_demo@invite.local",
                    "Jordan Taylor",
                    "usr_direct_doc_1",
                    "PAT-DEMO01",
                    now,
                ),
            )
            alex_safety = normalize_safety_profile(
                {
                    "allergies": ["Penicillin"],
                    "home_medications": ["Warfarin 5 mg daily"],
                    "chronic_conditions": ["Atrial Fibrillation"],
                    "guardian_name": "Elena Rivera",
                    "guardian_relationship": "Spouse",
                    "guardian_contact": "elena.rivera@demo.local",
                    "updated_by": "Dr. Priya Patel",
                    "updated_at": now,
                }
            )
            self._conn.execute(
                "UPDATE users SET safety_profile_json = ? WHERE id = 'usr_patient_alex'",
                (json.dumps(alex_safety),),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Hospitals
    # ------------------------------------------------------------------

    def create_hospital(self, name: str, care_code: str | None = None) -> dict[str, Any]:
        with self._lock:
            hosp_id = new_id("hosp")
            code = (care_code or generate_care_code("HOSP")).upper()
            while self._conn.execute(
                "SELECT 1 FROM hospitals WHERE care_code = ?", (code,)
            ).fetchone():
                code = generate_care_code("HOSP")
            now = utc_now_iso()
            self._conn.execute(
                "INSERT INTO hospitals (id, name, care_code, created_at) VALUES (?, ?, ?, ?)",
                (hosp_id, name.strip(), code, now),
            )
            self._conn.commit()
            return {"id": hosp_id, "name": name.strip(), "care_code": code, "created_at": now}

    def get_hospital(self, hospital_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM hospitals WHERE id = ?", (hospital_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_hospital_by_care_code(self, care_code: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM hospitals WHERE UPPER(care_code) = UPPER(?)",
                (care_code.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def set_hospital_byo_sharing(
        self, hospital_id: str, admin_user_id: str | None
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                "UPDATE hospitals SET byo_shared_admin_id = ? WHERE id = ?",
                (admin_user_id, hospital_id),
            )
            self._conn.commit()
            return self.get_hospital(hospital_id)

    def get_hospital_shared_byo_admin(self, hospital_id: str) -> dict[str, Any] | None:
        with self._lock:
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
    ) -> dict[str, Any]:
        with self._lock:
            code = care_code.upper() if care_code else None
            if role == "direct_clinician" and not code:
                code = generate_care_code("DR")
                while self._conn.execute(
                    "SELECT 1 FROM users WHERE care_code = ?", (code,)
                ).fetchone():
                    code = generate_care_code("DR")

            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO users (
                    id, email, local_password_hash, full_name, role,
                    hospital_id, care_code, assigned_clinician_id,
                    is_active, credits_used, byo_enabled, byo_masked_hint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 0, NULL, ?)
                """,
                (
                    user_id,
                    email.strip().lower(),
                    local_password_hash,
                    full_name.strip(),
                    role,
                    hospital_id,
                    code,
                    assigned_clinician_id,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = LOWER(?)",
                (email.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def get_clinician_by_care_code(self, care_code: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM users
                WHERE role = 'direct_clinician'
                  AND is_active = 1
                  AND UPPER(care_code) = UPPER(?)
                """,
                (care_code.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def get_safety_profile(self, user: dict[str, Any]) -> dict[str, Any]:
        return normalize_safety_profile(user.get("safety_profile_json"))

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
        with self._lock:
            user = self.get_user_by_id(patient_id)
            if not user:
                return None
            existing = self.get_safety_profile(user)
            now = utc_now_iso()
            updated_profile = normalize_safety_profile(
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
            self._conn.execute(
                "UPDATE users SET safety_profile_json = ? WHERE id = ?",
                (json.dumps(updated_profile), patient_id),
            )
            self._conn.commit()
            self._ensure_guardian_reminders_for_active_plan(patient_id)
            return self.get_user_by_id(patient_id)

    def _ensure_guardian_reminders_for_active_plan(self, patient_id: str) -> None:
        with self._lock:
            patient = self.get_user_by_id(patient_id)
            if not patient or (patient.get("episode_status") or "MONITORING") == "DISCHARGED":
                return
            sp = self.get_safety_profile(patient)
            if not (sp.get("guardian_name") or sp.get("guardian_contact")):
                return
            plan = self.get_latest_published_care_plan(patient_id)
            if not plan:
                return
            existing = self.list_reminders_for_patient(patient_id, care_plan_id=plan["id"])
            if any(r.get("recipient_type") == "GUARDIAN" for r in existing):
                return
            milestones = self.list_milestones(plan["id"])
            if not milestones:
                return
            now = utc_now_iso()
            generated = build_reminders_for_milestones(
                patient_id=patient_id,
                care_plan_id=plan["id"],
                milestones=milestones,
                safety_profile=sp,
                diagnosis_plain=(plan.get("structured") or {}).get("diagnosis_plain", "Recovery Care"),
                now=now,
            )
            for rem in generated:
                if rem.get("recipient_type") != "GUARDIAN":
                    continue
                self._conn.execute(
                    """
                    INSERT INTO reminders (
                        id, patient_id, care_plan_id, day_number, recipient_type,
                        recipient_label, title, message, status, sent_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        rem["id"],
                        rem["patient_id"],
                        rem["care_plan_id"],
                        rem["day_number"],
                        rem["recipient_type"],
                        rem["recipient_label"],
                        rem["title"],
                        rem["message"],
                        rem["status"],
                        rem["created_at"],
                    ),
                )
            self._conn.commit()

    def complete_and_discharge_patient(
        self,
        patient_id: str,
        *,
        summary_note: str = "",
        reopen_hours: int = 48,
    ) -> dict[str, Any] | None:
        from datetime import timedelta

        with self._lock:
            now_dt = datetime.now(timezone.utc)
            now = now_dt.isoformat()
            reopen_until = (now_dt + timedelta(hours=reopen_hours)).isoformat()
            self._conn.execute(
                """
                UPDATE users
                SET episode_status = 'DISCHARGED',
                    discharged_at = ?,
                    reopen_until = ?,
                    discharge_summary_note = ?
                WHERE id = ? AND role = 'patient'
                """,
                (now, reopen_until, summary_note.strip(), patient_id),
            )
            self._conn.execute(
                """
                UPDATE reminders
                SET status = 'CANCELLED'
                WHERE patient_id = ? AND status = 'SCHEDULED'
                """,
                (patient_id,),
            )
            self._conn.commit()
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
        with self._lock:
            cleaned_email = (email or "").strip().lower()
            if cleaned_email:
                existing = self._conn.execute(
                    "SELECT id FROM users WHERE LOWER(email) = LOWER(?)",
                    (cleaned_email,),
                ).fetchone()
                if existing:
                    raise ValueError("A user with this email already exists.")
            user_id = new_id("usr")
            stored_email = cleaned_email or f"pending_{user_id}@invite.local"
            code = generate_care_code("PAT")
            while self._conn.execute(
                "SELECT 1 FROM users WHERE UPPER(invite_code) = UPPER(?)",
                (code,),
            ).fetchone():
                code = generate_care_code("PAT")

            now = utc_now_iso()
            normalized_sp = normalize_safety_profile(safety_profile or {})
            normalized_sp["updated_at"] = now
            self._conn.execute(
                """
                INSERT INTO users (
                    id, email, local_password_hash, full_name, role,
                    hospital_id, care_code, assigned_clinician_id,
                    account_status, invite_code, preferred_language,
                    safety_profile_json, episode_status,
                    is_active, credits_used, byo_enabled, byo_masked_hint, created_at
                ) VALUES (?, ?, NULL, ?, 'patient', ?, NULL, ?, 'PENDING', ?, ?, ?, 'MONITORING', 1, 0, 0, NULL, ?)
                """,
                (
                    user_id,
                    stored_email,
                    full_name.strip(),
                    hospital_id,
                    assigned_clinician_id,
                    code,
                    preferred_language,
                    json.dumps(normalized_sp),
                    now,
                ),
            )
            self._conn.commit()
            return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def regenerate_patient_invite_code(self, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            user = self.get_user_by_id(patient_id)
            if (
                not user
                or user["role"] != "patient"
                or user.get("account_status") != "PENDING"
            ):
                return None
            code = generate_care_code("PAT")
            while self._conn.execute(
                "SELECT 1 FROM users WHERE UPPER(invite_code) = UPPER(?)",
                (code,),
            ).fetchone():
                code = generate_care_code("PAT")
            self._conn.execute(
                "UPDATE users SET invite_code = ? WHERE id = ?",
                (code, patient_id),
            )
            self._conn.commit()
            return self.get_user_by_id(patient_id)

    def get_pending_patient_by_invite_code(self, invite_code: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.*,
                       h.name AS hospital_name,
                       c.full_name AS assigned_clinician_name
                FROM users p
                LEFT JOIN hospitals h ON h.id = p.hospital_id
                LEFT JOIN users c ON c.id = p.assigned_clinician_id
                WHERE p.role = 'patient'
                  AND p.account_status = 'PENDING'
                  AND p.invite_code IS NOT NULL
                  AND UPPER(p.invite_code) = UPPER(?)
                """,
                (invite_code.strip(),),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            raw_email = str(d.get("email") or "")
            d["prefilled_email"] = (
                None if raw_email.endswith("@invite.local") else raw_email
            )
            return d

    def activate_pending_patient(
        self,
        *,
        patient_id: str,
        email: str,
        full_name: str,
        local_password_hash: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cleaned_email = email.strip().lower()
            conflict = self._conn.execute(
                "SELECT id FROM users WHERE LOWER(email) = LOWER(?) AND id != ?",
                (cleaned_email, patient_id),
            ).fetchone()
            if conflict:
                raise ValueError("An account with this email already exists.")
            self._conn.execute(
                """
                UPDATE users
                SET email = ?,
                    full_name = ?,
                    local_password_hash = ?,
                    account_status = 'ACTIVE',
                    invite_code = NULL,
                    is_active = 1
                WHERE id = ? AND role = 'patient' AND account_status = 'PENDING'
                """,
                (cleaned_email, full_name.strip(), local_password_hash, patient_id),
            )
            self._conn.commit()
            return self.get_user_by_id(patient_id)  # type: ignore[return-value]

    def set_user_active(self, user_id: str, is_active: bool) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                "UPDATE users SET is_active = ? WHERE id = ?",
                (1 if is_active else 0, user_id),
            )
            self._conn.commit()
            return self.get_user_by_id(user_id)

    def link_patient_care_team(
        self,
        patient_id: str,
        *,
        hospital_id: str | None,
        assigned_clinician_id: str | None,
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE users
                SET hospital_id = ?, assigned_clinician_id = ?
                WHERE id = ? AND role = 'patient'
                """,
                (hospital_id, assigned_clinician_id, patient_id),
            )
            self._conn.execute(
                """
                UPDATE care_plans
                SET hospital_id = ?, clinician_id = ?
                WHERE patient_id = ?
                """,
                (hospital_id, assigned_clinician_id, patient_id),
            )
            self._conn.execute(
                """
                UPDATE clinician_alerts
                SET hospital_id = ?, clinician_id = ?
                WHERE patient_id = ? AND status = 'OPEN'
                """,
                (hospital_id, assigned_clinician_id, patient_id),
            )
            self._conn.commit()
            return self.get_user_by_id(patient_id)

    def assign_hospital_patient(
        self,
        patient_id: str,
        hospital_id: str,
        clinician_id: str,
        *,
        reroute_open_alerts: bool = True,
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE users
                SET assigned_clinician_id = ?
                WHERE id = ? AND role = 'patient' AND hospital_id = ?
                """,
                (clinician_id, patient_id, hospital_id),
            )
            self._conn.execute(
                """
                UPDATE care_plans
                SET clinician_id = ?
                WHERE patient_id = ? AND hospital_id = ?
                """,
                (clinician_id, patient_id, hospital_id),
            )
            if reroute_open_alerts:
                self._conn.execute(
                    """
                    UPDATE clinician_alerts
                    SET clinician_id = ?, updated_at = ?
                    WHERE patient_id = ? AND hospital_id = ?
                      AND status IN ('OPEN', 'STABILIZED_FOLLOWUP')
                    """,
                    (clinician_id, utc_now_iso(), patient_id, hospital_id),
                )
            self._conn.commit()
            return self.get_user_by_id(patient_id)

    def list_hospital_clinicians(self, hospital_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT u.*,
                       (SELECT COUNT(*) FROM users p
                        WHERE p.role = 'patient' AND p.hospital_id = u.hospital_id
                          AND p.assigned_clinician_id = u.id) AS patient_count,
                       (SELECT COUNT(*) FROM clinician_alerts a
                        WHERE a.hospital_id = u.hospital_id
                          AND a.clinician_id = u.id
                          AND a.status IN ('OPEN', 'STABILIZED_FOLLOWUP')) AS open_alert_count
                FROM users u
                WHERE u.hospital_id = ? AND u.role = 'hospital_clinician'
                ORDER BY u.created_at ASC
                """,
                (hospital_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_patients_for_clinician(
        self, user: dict[str, Any]
    ) -> list[dict[str, Any]]:
        with self._lock:
            role = user["role"]
            if role == "hospital_admin":
                rows = self._conn.execute(
                    """
                    SELECT p.*,
                           c.full_name AS assigned_clinician_name,
                           (SELECT COUNT(*) FROM clinician_alerts a
                            WHERE a.patient_id = p.id
                              AND a.status IN ('OPEN', 'STABILIZED_FOLLOWUP')) AS open_alert_count,
                           (SELECT cp.created_at FROM care_plans cp
                            WHERE cp.patient_id = p.id
                            ORDER BY cp.created_at DESC LIMIT 1) AS latest_plan_at
                    FROM users p
                    LEFT JOIN users c ON c.id = p.assigned_clinician_id
                    WHERE p.role = 'patient' AND p.hospital_id = ?
                    ORDER BY p.full_name ASC
                    """,
                    (user["hospital_id"],),
                ).fetchall()
            elif role == "hospital_clinician":
                rows = self._conn.execute(
                    """
                    SELECT p.*,
                           c.full_name AS assigned_clinician_name,
                           (SELECT COUNT(*) FROM clinician_alerts a
                            WHERE a.patient_id = p.id
                              AND a.status IN ('OPEN', 'STABILIZED_FOLLOWUP')) AS open_alert_count,
                           (SELECT cp.created_at FROM care_plans cp
                            WHERE cp.patient_id = p.id
                            ORDER BY cp.created_at DESC LIMIT 1) AS latest_plan_at
                    FROM users p
                    LEFT JOIN users c ON c.id = p.assigned_clinician_id
                    WHERE p.role = 'patient'
                      AND p.hospital_id = ?
                      AND p.assigned_clinician_id = ?
                    ORDER BY p.full_name ASC
                    """,
                    (user["hospital_id"], user["id"]),
                ).fetchall()
            elif role == "direct_clinician":
                rows = self._conn.execute(
                    """
                    SELECT p.*,
                           c.full_name AS assigned_clinician_name,
                           (SELECT COUNT(*) FROM clinician_alerts a
                            WHERE a.patient_id = p.id
                              AND a.status IN ('OPEN', 'STABILIZED_FOLLOWUP')) AS open_alert_count,
                           (SELECT cp.created_at FROM care_plans cp
                            WHERE cp.patient_id = p.id
                            ORDER BY cp.created_at DESC LIMIT 1) AS latest_plan_at
                    FROM users p
                    LEFT JOIN users c ON c.id = p.assigned_clinician_id
                    WHERE p.role = 'patient' AND p.assigned_clinician_id = ?
                    ORDER BY p.full_name ASC
                    """,
                    (user["id"],),
                ).fetchall()
            else:
                return []
            return [dict(r) for r in rows]

    def get_public_profile(
        self, user: dict[str, Any], *, include_invite_code: bool = False
    ) -> dict[str, Any]:
        hospital_name = None
        if user.get("hospital_id"):
            hosp = self.get_hospital(user["hospital_id"])
            if hosp:
                hospital_name = hosp["name"]
        clinician_name = None
        if user.get("assigned_clinician_id"):
            doc = self.get_user_by_id(user["assigned_clinician_id"])
            if doc:
                clinician_name = doc["full_name"]
        raw_email = str(user.get("email") or "")
        display_email = "" if raw_email.endswith("@invite.local") else raw_email
        return {
            "id": user["id"],
            "email": display_email,
            "full_name": user["full_name"],
            "role": user["role"],
            "hospital_id": user.get("hospital_id"),
            "hospital_name": hospital_name,
            "care_code": user.get("care_code"),
            "assigned_clinician_id": user.get("assigned_clinician_id"),
            "assigned_clinician_name": clinician_name,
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
    # BYO Key Metadata (never stores raw API keys!)
    # ------------------------------------------------------------------

    def update_byo_metadata(
        self,
        user_id: str,
        *,
        enabled: bool,
        masked_hint: str | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE users SET byo_enabled = ?, byo_masked_hint = ? WHERE id = ?",
                (1 if enabled else 0, masked_hint, user_id),
            )
            self._conn.commit()

    def set_byo_enabled(self, user_id: str, enabled: bool) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE users SET byo_enabled = ? WHERE id = ?",
                (1 if enabled else 0, user_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Quota Ledger
    # ------------------------------------------------------------------

    def get_usage(self, scope_key: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT calls_used FROM usage_ledger WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()
            return int(row["calls_used"]) if row else 0

    def record_credit_usage(self, user_id: str, ip_hash: str, cookie_used: int = 0) -> tuple[int, int]:
        """Increment user, IP, and global usage atomically; returns (new_user_used, new_global_used)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT credits_used FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            current_user_used = int(row["credits_used"]) if row else 0
            new_user_used = max(current_user_used, cookie_used) + 1
            self._conn.execute(
                "UPDATE users SET credits_used = ? WHERE id = ?",
                (new_user_used, user_id),
            )
            ip_key = f"ip:{ip_hash}"
            self._conn.execute(
                """
                INSERT INTO usage_ledger (scope_key, calls_used) VALUES (?, 1)
                ON CONFLICT(scope_key) DO UPDATE SET calls_used = calls_used + 1
                """,
                (ip_key,),
            )
            self._conn.execute(
                """
                INSERT INTO usage_ledger (scope_key, calls_used) VALUES ('global', 1)
                ON CONFLICT(scope_key) DO UPDATE SET calls_used = calls_used + 1
                """,
                (),
            )
            global_used = self._conn.execute(
                "SELECT calls_used FROM usage_ledger WHERE scope_key = 'global'"
            ).fetchone()["calls_used"]
            self._conn.commit()
            return new_user_used, int(global_used)

    # ------------------------------------------------------------------
    # Care Plans, Milestones, Check-ins & Clinician Alerts
    # ------------------------------------------------------------------

    def save_care_plan_with_milestones(
        self,
        *,
        patient_id: str,
        hospital_id: str | None,
        clinician_id: str | None,
        raw_note: str,
        structured: dict[str, Any],
        milestones: list[dict[str, Any]],
    ) -> dict[str, Any]:
        with self._lock:
            plan_id = new_id("plan")
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO care_plans (
                    id, patient_id, hospital_id, clinician_id, raw_note, structured_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    patient_id,
                    hospital_id,
                    clinician_id,
                    raw_note,
                    json.dumps(structured),
                    now,
                ),
            )
            for m in milestones:
                self._conn.execute(
                    """
                    INSERT INTO milestones (
                        id, care_plan_id, patient_id, day_number, title, focus, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id("ms"),
                        plan_id,
                        patient_id,
                        m["day_number"],
                        m["title"],
                        m["focus"],
                        "UPCOMING",
                        now,
                    ),
                )
            self._conn.commit()
            return self.get_latest_care_plan(patient_id)  # type: ignore[return-value]

    def _hydrate_plan_row(self, row: sqlite3.Row) -> dict[str, Any]:
        plan = dict(row)
        plan["structured"] = json.loads(plan.pop("structured_json"))
        plan["status"] = plan.get("status") or "PUBLISHED"
        plan["version_number"] = int(plan.get("version_number") or 1)
        plan["preferred_language"] = plan.get("preferred_language") or "English"
        plan["safety_acknowledged"] = bool(plan.get("safety_acknowledged", 0))
        return plan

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
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version_number), 0) AS max_v FROM care_plans WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            next_version = int(row["max_v"]) + 1 if row else 1
            plan_id = new_id("plan")
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO care_plans (
                    id, patient_id, hospital_id, clinician_id, raw_note, structured_json,
                    status, version_number, preferred_language, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'DRAFT', ?, ?, ?)
                """,
                (
                    plan_id,
                    patient_id,
                    hospital_id,
                    clinician_id,
                    raw_note,
                    json.dumps(structured),
                    next_version,
                    preferred_language,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_care_plan_by_id(plan_id)  # type: ignore[return-value]

    def get_care_plan_by_id(self, plan_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM care_plans WHERE id = ?", (plan_id,)
            ).fetchone()
            return self._hydrate_plan_row(row) if row else None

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
        with self._lock:
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE care_plans
                SET status = 'ARCHIVED'
                WHERE patient_id = ? AND status = 'PUBLISHED' AND id != ?
                """,
                (patient_id, plan_id),
            )
            self._conn.execute(
                """
                UPDATE care_plans
                SET structured_json = ?,
                    status = 'PUBLISHED',
                    preferred_language = ?,
                    approved_by = ?,
                    approved_by_name = ?,
                    approved_at = ?,
                    safety_acknowledged = ?,
                    safety_acknowledged_by = ?,
                    safety_acknowledged_at = ?,
                    safety_ack_note = ?
                WHERE id = ? AND patient_id = ?
                """,
                (
                    json.dumps(structured),
                    preferred_language,
                    actor["id"],
                    actor["full_name"],
                    now,
                    1 if safety_acknowledged else 0,
                    actor["full_name"] if safety_acknowledged else None,
                    now if safety_acknowledged else None,
                    safety_ack_note.strip() if safety_acknowledged else None,
                    plan_id,
                    patient_id,
                ),
            )
            self._conn.execute(
                """
                UPDATE users
                SET preferred_language = ?,
                    episode_status = 'MONITORING',
                    discharged_at = NULL,
                    reopen_until = NULL,
                    teach_back_completed_at = NULL,
                    teach_back_score = NULL
                WHERE id = ?
                """,
                (preferred_language, patient_id),
            )
            self._conn.execute(
                "DELETE FROM milestones WHERE care_plan_id = ?", (plan_id,)
            )
            for m in milestones:
                self._conn.execute(
                    """
                    INSERT INTO milestones (
                        id, care_plan_id, patient_id, day_number, title, focus, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id("ms"),
                        plan_id,
                        patient_id,
                        m["day_number"],
                        m["title"],
                        m["focus"],
                        "UPCOMING",
                        now,
                    ),
                )
            self._conn.execute(
                """
                UPDATE reminders SET status = 'CANCELLED'
                WHERE patient_id = ? AND status = 'SCHEDULED'
                """,
                (patient_id,),
            )
            patient = self.get_user_by_id(patient_id)
            sp = self.get_safety_profile(patient) if patient else default_safety_profile()
            new_reminders = build_reminders_for_milestones(
                patient_id=patient_id,
                care_plan_id=plan_id,
                milestones=milestones,
                safety_profile=sp,
                diagnosis_plain=structured.get("diagnosis_plain", "Recovery Care"),
                now=now,
            )
            for rem in new_reminders:
                self._conn.execute(
                    """
                    INSERT INTO reminders (
                        id, patient_id, care_plan_id, day_number, recipient_type,
                        recipient_label, title, message, status, sent_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        rem["id"],
                        rem["patient_id"],
                        rem["care_plan_id"],
                        rem["day_number"],
                        rem["recipient_type"],
                        rem["recipient_label"],
                        rem["title"],
                        rem["message"],
                        rem["status"],
                        rem["created_at"],
                    ),
                )
            self._conn.execute(
                "DELETE FROM pending_labs WHERE patient_id = ? AND status = 'PENDING'",
                (patient_id,),
            )
            for lab in structured.get("pending_labs") or []:
                if not isinstance(lab, dict) or not (lab.get("name") or "").strip():
                    continue
                self._conn.execute(
                    """
                    INSERT INTO pending_labs (
                        id, patient_id, care_plan_id, name, due_window, purpose,
                        status, result_note, updated_by, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'PENDING', NULL, NULL, ?, ?)
                    """,
                    (
                        new_id("lab"),
                        patient_id,
                        plan_id,
                        str(lab.get("name", "")).strip(),
                        str(lab.get("due_window", "As scheduled")).strip(),
                        str(lab.get("purpose", "Follow-up monitoring")).strip(),
                        now,
                        now,
                    ),
                )
            self._conn.commit()
            return self.get_care_plan_by_id(plan_id)  # type: ignore[return-value]

    def list_reminders_for_patient(
        self, patient_id: str, *, care_plan_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            if care_plan_id:
                rows = self._conn.execute(
                    """
                    SELECT * FROM reminders
                    WHERE patient_id = ? AND care_plan_id = ?
                    ORDER BY
                        CASE status WHEN 'SENT' THEN 0 WHEN 'SCHEDULED' THEN 1 ELSE 2 END ASC,
                        CASE WHEN status = 'SENT' THEN COALESCE(sent_at, '') ELSE '' END DESC,
                        day_number ASC,
                        recipient_type ASC
                    """,
                    (patient_id, care_plan_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM reminders
                    WHERE patient_id = ?
                    ORDER BY
                        CASE status WHEN 'SENT' THEN 0 WHEN 'SCHEDULED' THEN 1 ELSE 2 END ASC,
                        CASE WHEN status = 'SENT' THEN COALESCE(sent_at, '') ELSE '' END DESC,
                        day_number ASC,
                        recipient_type ASC
                    """,
                    (patient_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def mark_reminder_sent(self, reminder_id: str, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE reminders
                SET status = 'SENT', sent_at = ?
                WHERE id = ? AND patient_id = ?
                """,
                (now, reminder_id, patient_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE id = ? AND patient_id = ?",
                (reminder_id, patient_id),
            ).fetchone()
            return dict(row) if row else None

    def get_latest_published_care_plan(self, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM care_plans
                WHERE patient_id = ? AND status = 'PUBLISHED'
                ORDER BY version_number DESC, created_at DESC, rowid DESC
                LIMIT 1
                """,
                (patient_id,),
            ).fetchone()
            return self._hydrate_plan_row(row) if row else None

    def get_latest_draft_care_plan(self, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM care_plans
                WHERE patient_id = ? AND status = 'DRAFT'
                ORDER BY version_number DESC, created_at DESC, rowid DESC
                LIMIT 1
                """,
                (patient_id,),
            ).fetchone()
            return self._hydrate_plan_row(row) if row else None

    def list_care_plans_for_patient(
        self, patient_id: str, *, include_drafts: bool = True
    ) -> list[dict[str, Any]]:
        with self._lock:
            if include_drafts:
                rows = self._conn.execute(
                    """
                    SELECT * FROM care_plans
                    WHERE patient_id = ?
                    ORDER BY version_number DESC, created_at DESC, rowid DESC
                    """,
                    (patient_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM care_plans
                    WHERE patient_id = ? AND status != 'DRAFT'
                    ORDER BY version_number DESC, created_at DESC, rowid DESC
                    """,
                    (patient_id,),
                ).fetchall()
            return [self._hydrate_plan_row(r) for r in rows]

    def get_latest_care_plan(self, patient_id: str) -> dict[str, Any] | None:
        return self.get_latest_published_care_plan(patient_id)

    def list_milestones(self, care_plan_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM milestones
                WHERE care_plan_id = ?
                ORDER BY day_number ASC
                """,
                (care_plan_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_milestone_status(
        self, care_plan_id: str, day_number: int, status: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE milestones
                SET status = ?, updated_at = ?
                WHERE care_plan_id = ? AND day_number = ?
                """,
                (status, utc_now_iso(), care_plan_id, day_number),
            )
            self._conn.commit()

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
        with self._lock:
            checkin_id = new_id("chk")
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO checkins (
                    id, care_plan_id, patient_id, day_number, meds_json,
                    symptoms_text, had_image, triage_json, risk_level, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkin_id,
                    care_plan_id,
                    patient_id,
                    day_number,
                    json.dumps(meds_taken),
                    symptoms_text,
                    1 if had_image else 0,
                    json.dumps(triage),
                    triage["risk_level"],
                    now,
                ),
            )
            self._conn.commit()
            return {
                "id": checkin_id,
                "care_plan_id": care_plan_id,
                "patient_id": patient_id,
                "day_number": day_number,
                "meds_taken": meds_taken,
                "symptoms_text": symptoms_text,
                "had_image": had_image,
                "triage": triage,
                "risk_level": triage["risk_level"],
                "created_at": now,
            }

    def list_checkins_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM checkins
                WHERE patient_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 25
                """,
                (patient_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["meds_taken"] = json.loads(d.pop("meds_json"))
                d["triage"] = json.loads(d.pop("triage_json"))
                d["had_image"] = bool(d["had_image"])
                out.append(d)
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
        with self._lock:
            alert_id = new_id("alrt")
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO clinician_alerts (
                    id, checkin_id, patient_id, clinician_id, hospital_id,
                    risk_level, sbar_summary, detected_signals_json, fhir_json,
                    status, acknowledged_by, acknowledged_by_name, ack_note,
                    severity_score, priority_tier, severity_factors_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', NULL, NULL, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    alert_id,
                    checkin_id,
                    patient_id,
                    clinician_id,
                    hospital_id,
                    risk_level,
                    sbar_summary,
                    json.dumps(detected_signals),
                    json.dumps(fhir_bundle),
                    int(severity_score),
                    priority_tier,
                    json.dumps(severity_factors or []),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_alert_by_id(alert_id)  # type: ignore[return-value]

    def _hydrate_alert_row(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["detected_signals"] = json.loads(d.pop("detected_signals_json"))
        d["fhir_bundle"] = json.loads(d.pop("fhir_json"))
        raw_factors = d.pop("severity_factors_json", "[]")
        try:
            d["severity_factors"] = json.loads(raw_factors) if raw_factors else []
        except Exception:
            d["severity_factors"] = []
        d["severity_score"] = int(d.get("severity_score") if d.get("severity_score") is not None else 50)
        d["priority_tier"] = d.get("priority_tier") or (
            "P1_CRITICAL" if d["severity_score"] >= 70 else "P2_URGENT" if d["severity_score"] >= 40 else "P3_FOLLOWUP"
        )
        hourly_updates = self.list_hourly_updates_for_alert(d["id"])
        d["hourly_updates"] = hourly_updates
        d["watch_active"] = bool(d.get("status") == "OPEN")
        d["needs_doctor_followup"] = d.get("status") in {"OPEN", "STABILIZED_FOLLOWUP"}
        last_ts = (
            hourly_updates[-1]["created_at"]
            if hourly_updates
            else d.get("created_at")
        )
        d["next_hourly_checkin_at"] = compute_next_hourly_checkin_at(
            d.get("status"), last_ts
        )
        sla_overdue, age_minutes = compute_alert_sla_status(
            d.get("status"),
            d.get("risk_level"),
            d.get("created_at"),
            hourly_updates,
        )
        d["sla_overdue"] = sla_overdue
        d["age_minutes"] = age_minutes
        return d

    def list_hourly_updates_for_alert(self, alert_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM hourly_updates
                WHERE alert_id = ?
                ORDER BY hour_index ASC, created_at ASC
                """,
                (alert_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    item["guidance"] = json.loads(item.pop("guidance_json"))
                except Exception:
                    item.pop("guidance_json", None)
                    item["guidance"] = {}
                item["emergency_warning"] = bool(item.get("emergency_warning", 0))
                out.append(item)
            return out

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
        with self._lock:
            cnt_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM hourly_updates WHERE alert_id = ?",
                (alert_id,),
            ).fetchone()
            hour_index = (int(cnt_row["cnt"]) if cnt_row else 0) + 1
            upd_id = new_id("hru")
            now = utc_now_iso()
            emergency_flag = bool(guidance.get("emergency_warning", False))
            self._conn.execute(
                """
                INSERT INTO hourly_updates (
                    id, alert_id, patient_id, hour_index, trend, status_note,
                    temperature, pain_level, guidance_json, emergency_warning, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    upd_id,
                    alert_id,
                    patient_id,
                    hour_index,
                    trend,
                    status_note.strip(),
                    (temperature or "").strip() or None,
                    pain_level,
                    json.dumps(guidance),
                    1 if emergency_flag else 0,
                    now,
                ),
            )
            parent = self._conn.execute(
                "SELECT risk_level, status, sbar_summary, severity_score, priority_tier, severity_factors_json FROM clinician_alerts WHERE id = ?",
                (alert_id,),
            ).fetchone()
            if parent:
                new_risk = "HIGH" if escalate_to_high else parent["risk_level"]
                new_status = new_alert_status or parent["status"]
                new_score = int(severity_score) if severity_score is not None else int(parent["severity_score"] or 50)
                new_tier = priority_tier or parent["priority_tier"] or "P2_URGENT"
                new_factors_json = (
                    json.dumps(severity_factors)
                    if severity_factors is not None
                    else (parent["severity_factors_json"] or "[]")
                )
                trend_summary = (clinician_trend_note or status_note).strip()
                new_sbar = (
                    f"{parent['sbar_summary']} [Hr {hour_index} {trend}: {trend_summary}]"
                )
                self._conn.execute(
                    """
                    UPDATE clinician_alerts
                    SET risk_level = ?,
                        status = ?,
                        severity_score = ?,
                        priority_tier = ?,
                        severity_factors_json = ?,
                        sbar_summary = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_risk,
                        new_status,
                        new_score,
                        new_tier,
                        new_factors_json,
                        new_sbar,
                        now,
                        alert_id,
                    ),
                )
            self._conn.commit()
            return {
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

    def get_alert_by_id(self, alert_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT a.*,
                       p.full_name AS patient_name,
                       p.email AS patient_email,
                       c.full_name AS clinician_name,
                       chk.day_number AS day_number,
                       chk.symptoms_text AS symptoms_text,
                       chk.had_image AS had_image
                FROM clinician_alerts a
                JOIN users p ON p.id = a.patient_id
                LEFT JOIN users c ON c.id = a.clinician_id
                JOIN checkins chk ON chk.id = a.checkin_id
                WHERE a.id = ?
                """,
                (alert_id,),
            ).fetchone()
            return self._hydrate_alert_row(row) if row else None

    def list_alerts_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT a.*,
                       p.full_name AS patient_name,
                       p.email AS patient_email,
                       c.full_name AS clinician_name,
                       chk.day_number AS day_number,
                       chk.symptoms_text AS symptoms_text,
                       chk.had_image AS had_image
                FROM clinician_alerts a
                JOIN users p ON p.id = a.patient_id
                LEFT JOIN users c ON c.id = a.clinician_id
                JOIN checkins chk ON chk.id = a.checkin_id
                WHERE a.patient_id = ?
                ORDER BY a.created_at DESC, a.rowid DESC
                """,
                (patient_id,),
            ).fetchall()
            return [self._hydrate_alert_row(r) for r in rows]

    def list_alerts_for_clinician(
        self,
        user: dict[str, Any],
        *,
        risk_level: str | None = None,
        clinician_id_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            clauses: list[str] = []
            params: list[Any] = []

            role = user["role"]
            if role == "hospital_admin":
                clauses.append("a.hospital_id = ?")
                params.append(user["hospital_id"])
                if clinician_id_filter:
                    clauses.append("a.clinician_id = ?")
                    params.append(clinician_id_filter)
            elif role == "hospital_clinician":
                clauses.append("a.hospital_id = ? AND a.clinician_id = ?")
                params.extend([user["hospital_id"], user["id"]])
            elif role == "direct_clinician":
                clauses.append("a.clinician_id = ?")
                params.append(user["id"])
            else:
                return []

            if risk_level:
                clauses.append("a.risk_level = ?")
                params.append(risk_level.upper())

            where_sql = " AND ".join(clauses)
            rows = self._conn.execute(
                f"""
                SELECT a.*,
                       p.full_name AS patient_name,
                       p.email AS patient_email,
                       c.full_name AS clinician_name,
                       chk.day_number AS day_number,
                       chk.symptoms_text AS symptoms_text,
                       chk.had_image AS had_image
                FROM clinician_alerts a
                JOIN users p ON p.id = a.patient_id
                LEFT JOIN users c ON c.id = a.clinician_id
                JOIN checkins chk ON chk.id = a.checkin_id
                WHERE {where_sql}
                ORDER BY
                    CASE a.status WHEN 'OPEN' THEN 0 WHEN 'STABILIZED_FOLLOWUP' THEN 1 ELSE 2 END ASC,
                    a.severity_score DESC,
                    CASE a.risk_level WHEN 'HIGH' THEN 0 WHEN 'MODERATE' THEN 1 ELSE 2 END ASC,
                    a.created_at DESC
                """,
                params,
            ).fetchall()
            return [self._hydrate_alert_row(r) for r in rows]

    def acknowledge_alert(
        self, alert_id: str, actor: dict[str, Any], note: str
    ) -> dict[str, Any] | None:
        with self._lock:
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE clinician_alerts
                SET status = 'ACKNOWLEDGED',
                    acknowledged_by = ?,
                    acknowledged_by_name = ?,
                    ack_note = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (actor["id"], actor["full_name"], note.strip(), now, alert_id),
            )
            self._conn.commit()
            return self.get_alert_by_id(alert_id)

    # ------------------------------------------------------------------
    # Med Pickup, Teach-Back, Pending Labs, Chat & Pill-Bottle Checks
    # ------------------------------------------------------------------

    def update_med_pickup(
        self, patient_id: str, *, status: str, note: str
    ) -> dict[str, Any] | None:
        with self._lock:
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE users
                SET med_pickup_status = ?,
                    med_pickup_note = ?,
                    med_pickup_updated_at = ?
                WHERE id = ? AND role = 'patient'
                """,
                (status, note.strip(), now, patient_id),
            )
            self._conn.commit()
            return self.get_user_by_id(patient_id)

    def record_teach_back(
        self, patient_id: str, *, score_label: str
    ) -> dict[str, Any] | None:
        with self._lock:
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE users
                SET teach_back_completed_at = ?,
                    teach_back_score = ?
                WHERE id = ? AND role = 'patient'
                """,
                (now, score_label, patient_id),
            )
            self._conn.commit()
            return self.get_user_by_id(patient_id)

    def list_pending_labs_for_patient(self, patient_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM pending_labs
                WHERE patient_id = ?
                ORDER BY
                    CASE status WHEN 'PENDING' THEN 0 WHEN 'COMPLETED' THEN 1 ELSE 2 END ASC,
                    created_at ASC
                """,
                (patient_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_pending_lab_status(
        self,
        lab_id: str,
        patient_id: str,
        *,
        status: str,
        result_note: str,
        updated_by_name: str,
    ) -> dict[str, Any] | None:
        with self._lock:
            now = utc_now_iso()
            cur = self._conn.execute(
                """
                UPDATE pending_labs
                SET status = ?,
                    result_note = ?,
                    updated_by = ?,
                    updated_at = ?
                WHERE id = ? AND patient_id = ?
                """,
                (
                    status,
                    result_note.strip() or None,
                    updated_by_name,
                    now,
                    lab_id,
                    patient_id,
                ),
            )
            if cur.rowcount == 0:
                return None
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM pending_labs WHERE id = ? AND patient_id = ?",
                (lab_id, patient_id),
            ).fetchone()
            return dict(row) if row else None

    def save_chat_message(
        self,
        *,
        patient_id: str,
        care_plan_id: str | None,
        sender: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            msg_id = new_id("msg")
            now = utc_now_iso()
            meta = dict(metadata or {})
            self._conn.execute(
                """
                INSERT INTO chat_messages (
                    id, patient_id, care_plan_id, sender, content, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    patient_id,
                    care_plan_id,
                    sender,
                    content.strip(),
                    json.dumps(meta),
                    now,
                ),
            )
            self._conn.commit()
            return {
                "id": msg_id,
                "patient_id": patient_id,
                "care_plan_id": care_plan_id,
                "sender": sender,
                "content": content.strip(),
                "metadata": meta,
                "created_at": now,
            }

    def list_chat_messages_for_patient(
        self, patient_id: str, *, limit: int = 30
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE patient_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (patient_id, limit),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in reversed(rows):
                item = dict(r)
                try:
                    item["metadata"] = json.loads(item.pop("metadata_json"))
                except Exception:
                    item.pop("metadata_json", None)
                    item["metadata"] = {}
                out.append(item)
            return out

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
        with self._lock:
            chk_id = new_id("msc")
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO med_safety_checks (
                    id, patient_id, query_text, had_photo, verdict,
                    identified_item, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chk_id,
                    patient_id,
                    query_text.strip(),
                    1 if had_photo else 0,
                    verdict,
                    identified_item.strip(),
                    json.dumps(result),
                    now,
                ),
            )
            self._conn.commit()
            return {
                "id": chk_id,
                "patient_id": patient_id,
                "query_text": query_text.strip(),
                "had_photo": bool(had_photo),
                "verdict": verdict,
                "identified_item": identified_item.strip(),
                "result": result,
                "created_at": now,
            }

    def list_med_safety_checks_for_patient(
        self, patient_id: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM med_safety_checks
                WHERE patient_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (patient_id, limit),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["had_photo"] = bool(item.get("had_photo", 0))
                try:
                    item["result"] = json.loads(item.pop("result_json"))
                except Exception:
                    item.pop("result_json", None)
                    item["result"] = {}
                out.append(item)
            return out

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
        with self._lock:
            log_id = new_id("aud")
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO phi_audit_logs (
                    id, actor_id, actor_role, hospital_id, action,
                    resource_type, resource_id, patient_id, ip_hash, outcome, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    actor_id,
                    actor_role,
                    hospital_id,
                    action,
                    resource_type,
                    resource_id,
                    patient_id,
                    ip_hash,
                    outcome,
                    now,
                ),
            )
            self._conn.commit()
            return {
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
                "created_at": now,
            }

    def list_phi_audit_logs(
        self, actor: dict[str, Any], *, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._lock:
            role = actor.get("role")
            if role == "hospital_admin" and actor.get("hospital_id"):
                rows = self._conn.execute(
                    """
                    SELECT * FROM phi_audit_logs
                    WHERE hospital_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (actor["hospital_id"], limit),
                ).fetchall()
            elif role == "direct_clinician":
                rows = self._conn.execute(
                    """
                    SELECT * FROM phi_audit_logs
                    WHERE actor_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (actor["id"], limit),
                ).fetchall()
            else:
                return []
            return [dict(r) for r in rows]
