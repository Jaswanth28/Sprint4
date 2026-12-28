# Continuous Post-Discharge Care (Prototype)

A Cloud Run-ready **AI Post-Discharge Recovery Companion** built with **FastAPI**, **Google GenAI Interactions API (`gemini-3.5-flash-lite`)**, **Google Cloud Identity Platform**, **Firestore Native Mode** (Always-Free tier), and **GCP Secret Manager** for per-user / optional hospital-shared BYO Gemini API keys.

> **Disclaimer:** Demonstration prototype only — not a medical device or substitute for emergency care.

---

## Key Capabilities

- **Doctor-Led Onboarding & One-Time Patient Activation**
  - Direct Clinicians, Hospital Clinicians, and Hospital Admins add discharged patients and receive a one-time **`PAT-XXXXXX`** Initial Code (with **Regenerate** button while pending).
  - Patients activate via their code, choose their email + password, and strictly handle follow-up check-ins.
- **Human-in-the-Loop Care Plan Review (`DRAFT → PUBLISHED → ARCHIVED`)**
  - Gemini drafts the plain-language Care Plan from text, **PDF (≤ 3 MB)**, or **Photo (≤ 2 MB, resized to `1024px`)**.
  - Clinicians review/edit medications, daily steps, diet/activity, red flags, and follow-up notes, then click **Approve & Publish** (0 AI credits).
  - Patients never see unapproved drafts; previous published plans stay viewable as read-only versioned history.
- **Multilingual Patient Guidance, Standardized English Clinical Alerts**
  - Supported patient languages: **English, Hindi, Telugu, Tamil, Spanish**.
  - Patient-facing Care Plans and Daily Pulse Check messages are translated; Clinician SBAR alerts and HL7 FHIR R4 Bundles stay standardized in English.
- **4-Role Access Control & Hospital Command Center**
  - `hospital_admin`: Manages multiple `hospital_clinician` accounts, reassigns patients (rerouting open alerts), and can optionally share their BYO key with hospital clinicians.
  - `hospital_clinician`, `direct_clinician`, `patient`: Strictly scoped data isolation.
- **Persistence & Cost Guardrails**
  - **Production (`STORAGE_BACKEND=firestore`):** Persists all accounts, hospitals, plans, alerts, and lifetime credit usage across Cloud Run cold starts (**$0/mo Always-Free tier**, zero custom composite indexes).
  - **Local dev (`STORAGE_BACKEND=sqlite`):** SQLite + seeded demo accounts (`DemoPass123!` and pending code `PAT-DEMO01`).
  - Lifetime caps (`10/user`, `20/IP`, `150 global`, `3 req/min` burst, `50` max users) with **finish-in-flight** grace (`HTTP 402` + BYO prompt on the next run).
  - BYO Gemini keys stored server-side in **GCP Secret Manager** (`pdc-byo-<hmac>`, **24h TTL**, never stored in browser storage).

---

## Local Quick Start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env   # add GEMINI_API_KEY
.venv/bin/uvicorn app.main:app --reload --port 8080
```

Run automated tests:
```bash
.venv/bin/python -m pytest -v tests/test_app.py
```

---

## Cloud Run Deployment Guide (`asia-south1`, Public URL, No Access Gate)

> **Note:** Once `gcloud` CLI is installed locally, always validate exact leaf flags with `gcloud help <leaf_command>` before executing (e.g., `gcloud help run deploy`, `gcloud help secrets create`, `gcloud help projects add-iam-policy-binding`).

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

### 2. Create Firestore Native Mode Database (Always-Free Tier)
1. Google Cloud Console → **Firestore** → **Create database**
2. Mode: **Native mode** · Location: **`asia-south1` (Mumbai)** (or `nam5`/`us-central1`).
3. Grant the Cloud Run runtime service account (`YOUR_PROJECT_NUMBER-compute@developer.gserviceaccount.com`) **`roles/datastore.user`**.

### 3. Enable Identity Platform (Email/Password — 50K MAU Free)
1. Console → **Identity Platform** → **Enable**.
2. **Add a Provider** → **Email / Password** → **Enable** → **Save**.
3. Copy the **Web API Key** for `FIREBASE_WEB_API_KEY`.

### 4. Create Admin Secrets & Split IAM in Secret Manager
```bash
printf "%s" "YOUR_GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=- --project=YOUR_PROJECT_ID
openssl rand -hex 32 | gcloud secrets create session-secret --data-file=- --project=YOUR_PROJECT_ID
```
Grant `YOUR_PROJECT_NUMBER-compute@developer.gserviceaccount.com`:
- `roles/secretmanager.secretAccessor` on `gemini-api-key` and `session-secret`
- Project-level `roles/secretmanager.viewer` + `secretmanager.secrets.create` (unconditional — create evaluates at project level)
- Conditional `roles/secretmanager.admin` restricted by CEL (using **`PROJECT_NUMBER`**, not Project ID):
  ```text
  resource.name.startsWith("projects/YOUR_PROJECT_NUMBER/secrets/pdc-byo-")
  ```

### 5. Deploy to Cloud Run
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
  --set-env-vars="GEMINI_MODEL=gemini-3.5-flash-lite,AUTH_PROVIDER=firebase,FIREBASE_WEB_API_KEY=YOUR_WEB_API_KEY,GCP_PROJECT_ID=YOUR_PROJECT_ID,STORAGE_BACKEND=firestore,FIRESTORE_DATABASE=(default),BYO_SECRET_BACKEND=gcp,BYO_SECRET_TTL_SECONDS=86400,MAX_BYO_SECRETS=25,PER_USER_TOTAL_LIMIT=10,PER_IP_TOTAL_LIMIT=20,GLOBAL_TOTAL_LIMIT=150,RATE_LIMIT_PER_MINUTE=3,MAX_REGISTERED_USERS=50,SEED_DEMO_DATA=false,ADMIN_CONTACT=you@example.com,DEMO_ACCESS_CODE="
```
