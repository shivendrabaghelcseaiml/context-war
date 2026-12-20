# Context War — Authority-First Placement Eligibility API

Automated grading API built with FastAPI and Google Gemini (`google-genai`) for the **Context War** hackathon challenge. Given a campus placement question and up to 30 short documents, it determines eligibility (`eligible`, `ineligible`, or `insufficient_info`) and returns the **mathematically minimal set of 1–5 document IDs** proving the decision.

## Architecture: 3-Stage Authority-First Pipeline

LLMs are never allowed to make the eligibility decision directly. **Perception** is strictly separated from **decision**:

```text
Request (case_id, question, up to 30 documents)
   │
   ▼
Stage 1 — LLM Authority Tagger & Fact Extractor (gemini-2.5-flash, temp=0.0, response_schema)
   • Classifies every document into:
     policy_final | policy_draft | official_record | official_correction | pending_notice | unofficial_noise
   • Extracts normalized policy rules: (metric, operator, value)
   • Extracts normalized student facts: (fact_metric, fact_value)
   • Detects supersedes_or_corrects_id links & normalizes "no/zero active backlogs" -> "0"
   │
   ▼
Stage 2 — Deterministic Python Rule Engine
   • Ignores policy_draft, unofficial_noise, and unrelated drive/student docs
   • Applies official_correction overrides over earlier official_record entries for the same metric
   • Evaluates every final policy rule deterministically in Python
   • Precedence: Disqualifier (Fail) > Equal-Authority Conflict > Missing/Pending > All Pass
   • Eligible:          [final_policy_id, ...minimal_proof_ids]
   • Ineligible:        [final_policy_id, first_disqualifier_id]
   • Conflict:          [final_policy_id, conflict_id_1, conflict_id_2]
   • Missing / Pending: [final_policy_id, ...pending_notice_ids]
   │
   ▼
Stage 3 — Hard Guardrail Validator
   • Enforces decision ∈ {eligible, ineligible, insufficient_info}
   • Deduplicates IDs preserving order
   • Filters out any ID not present in the request
   • Bounds evidence length strictly to 1..5 IDs
   │
   ▼
Response: { "case_id", "decision", "evidence" }
```

## API Contract

### `POST /api/context-war` (No Auth Required)

**Request:**
```json
{
  "case_id": "CW-001",
  "question": "Does Asha qualify for the Nexa drive?",
  "documents": [
    { "id": "D1", "text": "Nexa drive policy (final): CGPA of at least 7.0 and zero active backlogs." },
    { "id": "D2", "text": "Nexa drive policy (draft): CGPA of at least 7.5." },
    { "id": "D3", "text": "Official transcript, Asha: CGPA 7.2." },
    { "id": "D4", "text": "Message from a senior: Nexa now needs a CGPA of 8.0." },
    { "id": "D5", "text": "Exam cell record, Asha: no active backlogs." }
  ]
}
```

**Response:**
```json
{
  "case_id": "CW-001",
  "decision": "eligible",
  "evidence": ["D1", "D3", "D5"]
}
```

### Auxiliary Endpoints
- `GET /` — Dark-mode single-page live demo UI (`static/index.html`) showing documents grouped as **Green (Cited Evidence)**, **Gray Strikethrough (Superseded/Draft)**, and **Red (Unofficial Noise)**, plus a 30-document stress case preset.
- `GET /health` — Health check returning `{ status, model, gemini_configured }`.
- `POST /api/context-war/analyze` — Internal UI endpoint returning the strict decision alongside document classifications and rule evaluation traces. (`POST /api/context-war` remains strictly limited to `{ case_id, decision, evidence }`.)

## Pre-Built Libraries Disclosed

| Library | Purpose |
| --- | --- |
| `fastapi` | REST API routing, OpenAPI docs, static file serving |
| `uvicorn` | ASGI web server |
| `pydantic` | Request/response validation and Gemini structured output schema |
| `google-genai` | Official Google Gemini SDK (`gemini-2.5-flash`) |
| `python-dotenv` | Local `.env` loading for `GEMINI_API_KEY` |

## Local Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your key>

# 4. Run the server
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in your browser for the interactive demo UI.

### Run Automated Test Cases

With the server running in another terminal:

```bash
python test_cases.py
```

Covers 5 cases:
1. `CW-001` — Demo eligible (ignores draft & rumor)
2. `CW-002` — Single disqualifier ineligible (minimal proof excludes passing metric)
3. `CW-003` — Official correction overriding earlier official record
4. `CW-004` — Missing record with pending notice (`insufficient_info`)
5. `CW-005` — Conflicting equal-authority official records (`insufficient_info`)

## Render Deployment

Create a new **Web Service** on Render pointing to this repository:

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Environment Variable:** `GEMINI_API_KEY=<your key>` (optional: `GEMINI_MODEL=gemini-2.5-flash`)
- **Health Check Path:** `/health`

## Deployed Commit

- **Deployed Commit Hash:** `<REPLACE_WITH_DEPLOYED_GIT_COMMIT_HASH>`
