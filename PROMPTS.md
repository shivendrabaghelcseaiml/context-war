# PROMPTS.md — AI Usage & Engineering Log

This document summarizes how AI assistance was used to design, build, and test the **Context War** FastAPI project.

## 1. Architecture Design
- **Core Constraint:** Avoid letting an LLM decide eligibility directly or hallucinate citation IDs.
- **3-Stage Separation of Concerns:**
  1. **Stage 1 (Perception — LLM):** Use `google-genai` (`gemini-2.5-flash`, `temperature=0.0`) with Pydantic `response_schema` (`ExtractionPayload`) to tag each document's authority (`policy_final`, `policy_draft`, `official_record`, `official_correction`, `pending_notice`, `unofficial_noise`) and extract normalized rules (`metric`, `operator`, `value`), student facts (`fact_metric`, `fact_value`), and supersession links (`supersedes_or_corrects_id`).
  2. **Stage 2 (Decision — Deterministic Python):** Build a pure-Python rule engine with canonical metric/value normalization (mapping `"no active backlogs"` / `"zero active backlogs"` -> `"0"`, branch aliases, percentage stripping, numeric tolerance), authority precedence (`official_correction` overriding `official_record` for the same metric), conflict detection for equal-authority disagreements, and minimal proof selection (`Fail > Conflict > Missing > Pass`).
  3. **Stage 3 (Guardrail — Hard Validation):** Deduplicate IDs in order, drop any ID not present in the original request, ensure `decision` is strictly one of `eligible | ineligible | insufficient_info`, and bound evidence length to `[1, 5]`.

## 2. Implementation Summary
- **`main.py`:** Implemented FastAPI app with strict `ContextWarResponse` model on `POST /api/context-war`, `GET /health`, `GET /` serving `static/index.html`, and an isolated `POST /api/context-war/analyze` endpoint for the demo UI so the grading response stays strictly limited to `{ case_id, decision, evidence }`.
- **`static/index.html`:** Built a dependency-free dark-mode single-page interface with preloaded presets (`CW-001` through `CW-005` plus a 30-document stress case `CW-030`) that visually groups documents into Green (Cited Evidence), Gray Strikethrough (Superseded/Draft), Red (Unofficial Noise), plus Pending and Uncited Official sections.
- **Configuration & Packaging:** Added `requirements.txt`, `.env.example`, and `.gitignore`.

## 3. Testing Strategy
- **`test_cases.py`:** Authored 5 end-to-end HTTP tests using Python's standard library (`urllib.request`) targeting `http://127.0.0.1:8000/api/context-war`:
  1. `CW-001` — Eligible (draft and senior rumor ignored)
  2. `CW-002` — Ineligible (single disqualifier; passing metric omitted for minimality)
  3. `CW-003` — Eligible via `official_correction` overriding an older `official_record`
  4. `CW-004` — `insufficient_info` due to missing record + `pending_notice`
  5. `CW-005` — `insufficient_info` due to conflicting equal-authority official records
- **Contract Verification:** Every test strictly asserts exact response keys (`{"case_id", "decision", "evidence"}`), allowed decision values, unique valid IDs, and length bounds `[1, 5]`.
