# Continuous Post-Discharge Care

![Continuous Post-Discharge Care Thumbnail](thumbnail.png)

A Cloud Run-hosted, AI-powered **post-discharge recovery companion** built with **FastAPI**, **Google GenAI Interactions API (Gemini)**, **Google Cloud Identity Platform**, **Firestore Native Mode**, and **GCP Secret Manager**.

> **Live Demo:** https://post-discharge-care-1006349455130.asia-south1.run.app  
> **Disclaimer:** Demonstration prototype only — not a medical device or substitute for professional medical advice or emergency services.

---

## Mock Credentials (Live Demo Testing)

All 4 accounts below are pre-seeded on the live Cloud Run deployment (`gdp-event-iuwghe`, Identity Platform + Firestore). **Alex Rivera** already has a published `v1` post-appendectomy care plan (`Ibuprofen` marked `STOP / HOLD`, `INR Monitoring` pending lab, 3-question Teach-Back quiz), a sent Day-1 Guardian reminder, and a live **`OPEN` `P1 CRITICAL` (`93/100`) alert** ready in Dr. Priya Patel's queue.

| Role | Name | Email | Password | What to Explore |
|---|---|---|---|---|
| **Hospital Clinician** | Dr. Priya Patel | `dr.patel@metrocare-demo.example` | `DemoPass2026!` | `/alerts` (`P1 CRITICAL` alert + factor chips + Quick-Reply chips), `/patients` (Monitor, AI Pre-Visit Clinical Brief, Live Recovery Card), HIPAA status |
| **Hospital Admin** | Jordan Reyes (`Metro Care Hospital`) | `admin@metrocare-demo.example` | `DemoPass2026!` | `/hospital` (manage clinicians, patient load balancing), `/alerts` (SLA takeover), `/patients` (add patient + QR invite), **HIPAA & Audit Log** |
| **Direct Clinician** | Dr. Rohan Sharma | `dr.sharma@directclinic-demo.example` | `DemoPass2026!` | Solo clinician workspace (`/alerts`, `/patients`), own audit logs, BYO Gemini Key settings |
| **Patient** | Alex Rivera | `alex.rivera@metrocare-demo.example` | `DemoPass2026!` | `/overview` (Hourly Live Status Watch Active), `/care-plan` (`STOP / HOLD` banner, reconciliation, OTC warnings, Pending Labs, Teach-Back), `/checkin`, `/ai-tools` (Pill-Bottle Vision + Chat Agent), `/reminders` (sent Guardian reminder + `.ics` download), **ER Card** |

*(The one-time invite code `PAT-9EC12D` used to activate Alex Rivera is now consumed; clinicians can click **+ Add Patient** to generate a fresh `PAT-XXXXXX` code and QR code anytime.)*

---

## Architecture

```mermaid
flowchart LR
    subgraph Users["Browser SPA (Multi-Route)"]
        P["Patient Companion<br/>/overview /care-plan /checkin /ai-tools /reminders"]
        C["Clinician & Hospital Admin<br/>/alerts /patients /hospital"]
    end

    subgraph CR["Google Cloud Run (asia-south1 · FastAPI)"]
        MW["HIPAA Safeguards Middleware<br/>No-Cache Headers · Idle Timeout · Audit Log"]
        API["REST API & CareWorkflowEngine<br/>QuotaGuard · Severity Engine (0-100)"]
        AG["GeminiAgentRunner<br/>Interactions API (store=False)"]
    end

    subgraph GCP["Google Cloud Platform"]
        IDP["Identity Platform<br/>Email/Password + Custom Claims"]
        FS["Firestore Native Mode<br/>Users · Plans · Alerts · Hourly · Labs · Audit"]
        SM["Secret Manager<br/>Admin Secrets + 24h BYO Keys (pdc-byo-*)"]
        GM["Gemini API<br/>Multimodal Structured JSON"]
    end

    P --> MW
    C --> MW
    MW --> API
    API --> IDP
    API --> FS
    API --> SM
    API --> AG
    AG --> GM
```

---

## Key Capabilities

- **Doctor-Led Onboarding & QR Activation:** Clinicians/Hospital Admins register discharged patients with allergies, home meds, chronic conditions, and guardian contact — generating a one-time `PAT-XXXXXX` code, scannable **QR code** (`?invite=` deep-link), and WhatsApp/SMS copy text.
- **Safety-Gated AI Care Plans (Human-in-the-Loop):** Ingests discharge text, **PDF (≤ 3 MB)**, or **photo (≤ 2 MB)** into the patient's home language (**English, Hindi, Telugu, Tamil, Spanish**) while keeping clinical safety warnings standardized in English. Includes:
  - **Medication Reconciliation** (`NEW`, `CONTINUE`, `DOSE_CHANGED`, **`STOP_HOLD`**)
  - **`CRITICAL` Allergy & Interaction Gate** (clinician must acknowledge before publishing)
  - **Never Mix With (OTC & Food)** warnings
  - **Pending Labs** tracker (`PENDING → COMPLETED → REVIEWED`)
  - **3-Question Discharge Teach-Back** quiz (`Plan Understood ✓` badge on clinician roster)
- **Zero-Friction Patient & Guardian Companion:** Multi-route UI with **Refresh** button, voice read-aloud and dictation, **1-Tap "All Good Today"** (0 AI credits), Day-1 **Prescription Pickup Check**, downloadable **`.ics` calendar reminders**, **ER / Paramedic Emergency Card**, and printable **Live Recovery Card**.
- **Multimodal Safety & Grounded Chat Agents:**
  - **Scan Pill Bottle / Is This Safe?**: Gemini Vision + text check returning `SAFE` / `CAUTION` / `DO_NOT_TAKE` with automatic `HIGH` clinician alert on dangerous exposures.
  - **Ask About My Recovery**: Grounded multi-turn chat with a **red-flag tripwire** that auto-alerts the doctor and activates Hourly Watch.
- **Deterministic Severity Engine (`0–100`) & Auto-Pausing Hourly Watch:** Ranks alerts by clinical acuity (`P1 CRITICAL` / `P2 URGENT` / `P3 FOLLOW-UP`) using symptoms, allergies, missed high-risk medications, vitals, comorbidities, and trajectory. Patients get immediate non-prescribing stabilization steps and hourly status checks that **auto-pause on `BETTER`** while keeping the alert in the doctor's queue until acknowledged. Discharged patients keep a **48-hour safety ping-back window**.
- **HIPAA Technical Safeguards & Cost Controls:** `Cache-Control: no-store`, security headers (`X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff`, conditional HSTS), 30-min sliding idle session timeout, immutable RBAC-scoped `phi_audit_logs` (hashed IP, zero raw PHI), zero-retention AI calls (`store=False`), GCP Secret Manager BYO keys (24h TTL), and lifetime quota caps (`10/user`, `20/IP`, `150` global).

---

## Screenshots

| Hospital Admin (`/hospital`) | QR Code Patient Onboarding |
|---|---|
| ![Hospital Admin](docs/screenshots/01_hospital_admin.png) | ![Patient Invite QR](docs/screenshots/02_patient_invite_qr.png) |

| Safety-Gated Draft Review (`CRITICAL` Conflicts) | Patient Care Plan (`STOP / HOLD` Banner) |
|---|---|
| ![Safety-Gated Draft Review](docs/screenshots/03_safety_gated_draft_review.png) | ![Patient Care Plan](docs/screenshots/04_patient_care_plan_stop_hold.png) |

| Patient & Guardian Reminders (`SENT`) | Hourly Live Status Watch Active |
|---|---|
| ![Patient & Guardian Reminders](docs/screenshots/05_patient_guardian_reminders.png) | ![Hourly Live Status Watch](docs/screenshots/06_hourly_live_watch.png) |

| Clinician `P1 CRITICAL` Alert Queue | Direct Clinician Workspace |
|---|---|
| ![Clinician P1 Alert Queue](docs/screenshots/07_clinician_p1_alert_queue.png) | ![Direct Clinician Dashboard](docs/screenshots/08_direct_clinician_dashboard.png) |

---

## Local Quick Start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY
.venv/bin/uvicorn app.main:app --reload --port 8080
```

Local dev uses SQLite (`STORAGE_BACKEND=sqlite`) and offline auth (`AUTH_PROVIDER=local`) with seeded sandbox accounts (`DemoPass123!`, pending code `PAT-DEMO01`).

Run automated tests:
```bash
.venv/bin/python -m pytest -v tests/test_app.py
```

---

## Cloud Run Deployment Guide (`asia-south1`)

### 1. Enable Required APIs
```bash
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  identitytoolkit.googleapis.com \
  firestore.googleapis.com \
  --project=YOUR_PROJECT_ID
```

### 2. Create Firestore Native Mode Database & Identity Platform
- Create a **Firestore Native mode** `(default)` database in `asia-south1` (Always-Free tier).
- Enable **Identity Platform** with the **Email / Password** provider and note the **Web API Key**.

### 3. Create Secrets & Grant IAM Roles
```bash
printf "%s" "YOUR_GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=- --project=YOUR_PROJECT_ID
openssl rand -hex 32 | gcloud secrets create session-secret --data-file=- --project=YOUR_PROJECT_ID
```
Grant `YOUR_PROJECT_NUMBER-compute@developer.gserviceaccount.com`:
- `roles/datastore.user`
- `roles/run.builder`
- `roles/firebaseauth.admin` *(required for Identity Platform user creation & session cookies)*
- `roles/secretmanager.viewer`
- `roles/secretmanager.secretAccessor` on `gemini-api-key` and `session-secret`
- Conditional `roles/secretmanager.admin` with CEL (`PROJECT_NUMBER`, not Project ID):
  ```text
  resource.name.startsWith("projects/YOUR_PROJECT_NUMBER/secrets/pdc-byo-")
  ```

### 4. Deploy to Cloud Run
```bash
gcloud run deploy post-discharge-care \
  --source . \
  --project=YOUR_PROJECT_ID \
  --region=asia-south1 \
  --no-invoker-iam-check \
  --min-instances=0 \
  --max-instances=1 \
  --cpu=1 \
  --memory=512Mi \
  --concurrency=20 \
  --timeout=30 \
  --set-secrets="GEMINI_API_KEY=gemini-api-key:latest,SESSION_SECRET=session-secret:latest" \
  --set-env-vars="AUTH_PROVIDER=firebase,FIREBASE_WEB_API_KEY=YOUR_WEB_API_KEY,GCP_PROJECT_ID=YOUR_PROJECT_ID,STORAGE_BACKEND=firestore,FIRESTORE_DATABASE=(default),BYO_SECRET_BACKEND=gcp,BYO_SECRET_TTL_SECONDS=86400,MAX_BYO_SECRETS=25,PER_USER_TOTAL_LIMIT=10,PER_IP_TOTAL_LIMIT=20,GLOBAL_TOTAL_LIMIT=150,RATE_LIMIT_PER_MINUTE=3,MAX_REGISTERED_USERS=50,SESSION_IDLE_TIMEOUT_MINUTES=30,SEED_DEMO_DATA=false,ADMIN_CONTACT=you@example.com,DEMO_ACCESS_CODE="
```
