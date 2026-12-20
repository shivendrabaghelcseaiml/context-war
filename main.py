from __future__ import annotations

import logging
import os
import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("context_war")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(
    title="Context War API",
    description=(
        "Authority-first 3-stage campus placement eligibility grader. "
        "Separates LLM perception (Stage 1) from deterministic Python "
        "rule evaluation (Stage 2) and hard evidence validation (Stage 3)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Strict API Contract Models
# ---------------------------------------------------------------------------


class DocumentInput(BaseModel):
    id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class ContextWarRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    documents: list[DocumentInput] = Field(..., min_length=1, max_length=30)


DecisionType = Literal["eligible", "ineligible", "insufficient_info"]


class ContextWarResponse(BaseModel):
    case_id: str
    decision: DecisionType
    evidence: list[str] = Field(..., min_length=1, max_length=5)


# ---------------------------------------------------------------------------
# Stage 1 Structured Extraction Models (google-genai response_schema)
# ---------------------------------------------------------------------------


class DocCategory(str, Enum):
    policy_final = "policy_final"
    policy_draft = "policy_draft"
    official_record = "official_record"
    official_correction = "official_correction"
    pending_notice = "pending_notice"
    unofficial_noise = "unofficial_noise"


class PolicyRule(BaseModel):
    metric: str = Field(
        ...,
        description=(
            "Canonical snake_case metric name (e.g., cgpa, active_backlogs, "
            "total_backlogs, attendance_pct, branch, degree, passing_year, "
            "tenth_pct, twelfth_pct, internship_months)."
        ),
    )
    operator: str = Field(
        ...,
        description="One of: '>=', '<=', '>', '<', '==', '!=', 'in', 'not_in'.",
    )
    value: str = Field(
        ...,
        description=(
            "Normalized target value as string. Use '0' for zero/no backlogs. "
            "For 'in'/'not_in', comma-separated lowercase values e.g. 'cse,it,ece'."
        ),
    )


class StudentFact(BaseModel):
    fact_metric: str = Field(
        ...,
        description=(
            "Canonical snake_case metric name matching policy rules (e.g., cgpa, "
            "active_backlogs, total_backlogs, attendance_pct, branch, degree, passing_year)."
        ),
    )
    fact_value: str = Field(
        ...,
        description=(
            "Normalized student value as string. Normalize 'no active backlogs', "
            "'zero active backlogs', 'none', 'nil', 'all clear' to '0'."
        ),
    )
    is_pending: bool = Field(
        default=False,
        description="True if this fact is explicitly marked provisional, pending, or awaiting verification.",
    )


class TaggedDocument(BaseModel):
    id: str = Field(..., description="Exact document ID from the request.")
    category: DocCategory
    applies_to_drive: bool = Field(
        default=True,
        description="False only if the document clearly refers to a different company/drive than asked.",
    )
    applies_to_student: bool = Field(
        default=True,
        description="False only if the document clearly refers to a different student than asked.",
    )
    authority_rank: int = Field(
        default=0,
        description=(
            "Optional numeric revision/date key (e.g. YYYYMMDD like 20260415 or version number) "
            "if explicitly stated in the document; otherwise 0. Higher means newer."
        ),
    )
    rules: list[PolicyRule] = Field(
        default_factory=list,
        description="Eligibility rules extracted from this document (primarily for policy_final).",
    )
    facts: list[StudentFact] = Field(
        default_factory=list,
        description="Student facts extracted from this document (primarily for official_record and official_correction).",
    )
    supersedes_or_corrects_id: Optional[str] = Field(
        default=None,
        description="Exact ID of an earlier document that this document replaces, amends, or corrects, else null.",
    )
    affected_metric: Optional[str] = Field(
        default=None,
        description="Normalized metric name targeted by a pending_notice or official_correction, else null.",
    )
    reason: str = Field(
        default="",
        description="Brief one-sentence justification for the category assignment.",
    )


class ExtractionPayload(BaseModel):
    documents: list[TaggedDocument]


# ---------------------------------------------------------------------------
# Internal Trace / UI Analysis Models (used ONLY by /api/context-war/analyze)
# ---------------------------------------------------------------------------


class EvaluatedRuleTrace(BaseModel):
    metric: str
    operator: str
    expected_value: str
    policy_id: str
    actual_value: Optional[str] = None
    status: Literal["pass", "fail", "conflict", "missing"]
    source_ids: list[str] = Field(default_factory=list)
    note: str = ""


class DocumentTrace(BaseModel):
    id: str
    text: str
    category: str
    visual_group: Literal["evidence", "superseded_or_draft", "noise", "pending", "official_other"]
    is_cited: bool
    is_superseded: bool
    supersedes_or_corrects_id: Optional[str] = None
    applies_to_drive: bool = True
    applies_to_student: bool = True
    rules: list[PolicyRule] = Field(default_factory=list)
    facts: list[StudentFact] = Field(default_factory=list)
    reason: str = ""


class AnalyzeResponse(BaseModel):
    case_id: str
    decision: DecisionType
    evidence: list[str]
    policy_ids: list[str]
    superseded_ids: list[str]
    summary_reason: str
    evaluated_rules: list[EvaluatedRuleTrace]
    documents: list[DocumentTrace]
    model: str


# ---------------------------------------------------------------------------
# Stage 1: LLM Authority Tagger & Fact Extractor
# ---------------------------------------------------------------------------

STAGE1_SYSTEM_PROMPT = """You are Stage 1 of an authority-first campus placement eligibility grader.
Your job is ONLY perception: classify EVERY document by authority and extract normalized rules/facts.
Do NOT decide whether the student is eligible, ineligible, or insufficient_info.

For each document, preserve its EXACT `id` and classify it into EXACTLY one category:
1. `policy_final`: Official, final, approved, confirmed placement drive policy/criteria for the drive in the question.
2. `policy_draft`: Draft, tentative, proposed, preliminary, expired, or superseded policy documents.
3. `official_record`: Official transcript, exam cell record, registrar record, verified portal export, attendance sheet, or department record stating student facts.
4. `official_correction`: Official addendum, corrigendum, re-evaluation update, revised/amended transcript, or updated official record correcting an earlier official record.
5. `pending_notice`: Official notice stating that a student's record/result/metric is pending, under re-evaluation, provisional, delayed, or awaiting verification.
6. `unofficial_noise`: Rumors, WhatsApp/chat messages, senior/friend advice, social posts, guesses, anonymous notes, unrelated chatter, OR records/policies about a completely different student or company.

Important extraction rules:
- Set `applies_to_drive=false` if a policy/notice is clearly for a different company/drive than the one asked in the question.
- Set `applies_to_student=false` if a record/correction/notice is clearly for a different student than the one asked in the question.
- Extract `rules` (`metric`, `operator`, `value`) for `policy_final` documents (and optionally `policy_draft` for display).
  - Split compound criteria into separate rules (e.g., CGPA >= 7.0 AND zero active backlogs -> two rules).
  - Operators: `>=`, `<=`, `>`, `<`, `==`, `!=`, `in`, `not_in`.
  - "at least X" / "minimum X" -> `>=`.
  - "at most X" / "no more than X" / "up to X" -> `<=`.
  - "zero active backlogs" / "no active backlogs" -> `metric="active_backlogs", operator="==", value="0"`.
  - "only for CSE/IT" / "eligible branches: CSE, IT" -> `metric="branch", operator="in", value="cse,it"`.
- Extract `facts` (`fact_metric`, `fact_value`) for `official_record` and `official_correction` documents.
  - Normalize "no active backlogs", "zero active backlogs", "none", "nil", "all clear", "0 active backlogs" to `fact_metric="active_backlogs", fact_value="0"`.
  - If a record is strictly provisional / awaiting verification, set `is_pending=true`.
- Use consistent canonical snake_case metric names across BOTH rules and facts:
  - `cgpa`
  - `active_backlogs`
  - `total_backlogs`
  - `attendance_pct` (numeric string without `%`)
  - `tenth_pct` (numeric string without `%`)
  - `twelfth_pct` (numeric string without `%`)
  - `branch` (lowercase short code: `cse`, `it`, `ece`, `ee`, `me`, `ce`, etc.)
  - `degree` (lowercase: `btech`, `mtech`, `mca`, `bca`, `bsc`, etc.)
  - `passing_year` (4-digit year string)
  - `internship_months`
  - `has_active_offer` (`"true"` or `"false"`)
  - For any other metric, choose one consistent snake_case name.
- Set `supersedes_or_corrects_id` to the exact document ID that an `official_correction` or newer `policy_final` replaces/corrects whenever identifiable (either explicitly named or unambiguously matching an earlier `official_record` for the same student and metric).
- Set `authority_rank` to `YYYYMMDD` if an explicit date is present (e.g., 2026-03-14 -> 20260314), or a version integer if explicitly versioned, else 0.
- Set `affected_metric` for `pending_notice` (and `official_correction` when targeting a single metric).
- Never invent facts or rules not supported by the document text.
- Output every document ID from the request exactly once."""


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise HTTPException(
            status_code=503,
            detail=(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env "
                "and set a valid Gemini API key."
            ),
        )
    return genai.Client(api_key=api_key)


def run_stage1_extract(req: ContextWarRequest) -> list[TaggedDocument]:
    client = get_gemini_client()

    docs_block = "\n".join(f"[{doc.id}] {doc.text}" for doc in req.documents)
    user_prompt = (
        f"Case ID: {req.case_id}\n"
        f"Question: {req.question}\n\n"
        f"Documents ({len(req.documents)} total):\n"
        f"{docs_block}\n\n"
        "Classify every document and extract all normalized rules and facts."
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=STAGE1_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ExtractionPayload,
            ),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Stage 1 Gemini call failed for case %s", req.case_id)
        raise HTTPException(
            status_code=502,
            detail=f"Stage 1 LLM extraction failed: {type(exc).__name__}: {exc}",
        ) from exc

    parsed = getattr(response, "parsed", None)
    if parsed is None:
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise HTTPException(
                status_code=502,
                detail="Stage 1 LLM returned an empty structured response.",
            )
        try:
            parsed = ExtractionPayload.model_validate_json(raw_text)
        except Exception as exc:
            logger.exception("Failed to parse Stage 1 JSON for case %s", req.case_id)
            raise HTTPException(
                status_code=502,
                detail=f"Stage 1 structured output validation failed: {exc}",
            ) from exc

    if isinstance(parsed, dict):
        parsed = ExtractionPayload.model_validate(parsed)

    # Index by exact valid IDs and ensure every input document has an entry.
    valid_ids = {d.id for d in req.documents}
    by_id: dict[str, TaggedDocument] = {}
    for item in parsed.documents:
        if item.id in valid_ids and item.id not in by_id:
            by_id[item.id] = item

    ordered_tags: list[TaggedDocument] = []
    for doc in req.documents:
        if doc.id in by_id:
            ordered_tags.append(by_id[doc.id])
        else:
            ordered_tags.append(
                TaggedDocument(
                    id=doc.id,
                    category=DocCategory.unofficial_noise,
                    applies_to_drive=False,
                    applies_to_student=False,
                    reason="Omitted by Stage 1 tagger; defaulted to noise.",
                )
            )
    return ordered_tags


# ---------------------------------------------------------------------------
# Stage 2: Normalization & Deterministic Python Rule Engine
# ---------------------------------------------------------------------------

_METRIC_ALIASES: dict[str, str] = {
    "gpa": "cgpa",
    "grade_point_average": "cgpa",
    "cumulative_gpa": "cgpa",
    "active_backlog": "active_backlogs",
    "current_backlogs": "active_backlogs",
    "standing_backlogs": "active_backlogs",
    "standing_arrears": "active_backlogs",
    "active_arrears": "active_backlogs",
    "live_backlogs": "active_backlogs",
    "backlogs": "active_backlogs",
    "backlog": "active_backlogs",
    "total_backlog": "total_backlogs",
    "history_of_backlogs": "total_backlogs",
    "backlog_history": "total_backlogs",
    "attendance": "attendance_pct",
    "attendance_percentage": "attendance_pct",
    "10th_pct": "tenth_pct",
    "10th_percentage": "tenth_pct",
    "class_10_pct": "tenth_pct",
    "12th_pct": "twelfth_pct",
    "12th_percentage": "twelfth_pct",
    "class_12_pct": "twelfth_pct",
    "department": "branch",
    "major": "branch",
    "stream": "branch",
    "discipline": "branch",
    "graduation_year": "passing_year",
    "grad_year": "passing_year",
    "batch": "passing_year",
    "batch_year": "passing_year",
    "existing_offer": "has_active_offer",
    "active_offer": "has_active_offer",
    "placed": "has_active_offer",
}

_BRANCH_ALIASES: dict[str, str] = {
    "cs": "cse",
    "computer science": "cse",
    "computer science and engineering": "cse",
    "computer science & engineering": "cse",
    "computer_science": "cse",
    "information technology": "it",
    "information_technology": "it",
    "electronics and communication": "ece",
    "electronics and communication engineering": "ece",
    "electronics & communication": "ece",
    "electrical engineering": "ee",
    "electrical and electronics": "eee",
    "mechanical engineering": "me",
    "mech": "me",
    "civil engineering": "ce",
    "artificial intelligence": "ai",
    "data science": "ds",
}

_ZERO_PHRASES = {
    "0",
    "0.0",
    "zero",
    "no",
    "none",
    "nil",
    "clear",
    "all clear",
    "no backlogs",
    "zero backlogs",
    "no active backlogs",
    "zero active backlogs",
    "no active backlog",
    "no arrears",
    "zero arrears",
    "no standing backlogs",
    "no live backlogs",
}

_TRUE_PHRASES = {"true", "yes", "y", "1", "active", "placed"}
_FALSE_PHRASES = {"false", "no", "n", "0", "none", "unplaced", "not placed"}


def normalize_metric(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return _METRIC_ALIASES.get(cleaned, cleaned)


def normalize_operator(raw: str) -> str:
    op = raw.strip().lower()
    mapping = {
        "gte": ">=",
        "=>": ">=",
        "at_least": ">=",
        "min": ">=",
        "lte": "<=",
        "=<": "<=",
        "at_most": "<=",
        "max": "<=",
        "gt": ">",
        "lt": "<",
        "eq": "==",
        "=": "==",
        "equals": "==",
        "ne": "!=",
        "neq": "!=",
        "<>": "!=",
        "not_equals": "!=",
        "not in": "not_in",
    }
    return mapping.get(op, op)


def _normalize_single_token(metric: str, token: str) -> str:
    val = token.strip().lower()

    if "backlog" in metric or "arrear" in metric:
        if val in _ZERO_PHRASES:
            return "0"
        m = re.match(r"^(-?\d+(?:\.\d+)?)\s*(?:active\s+)?(?:backlog|backlogs|arrear|arrears)?$", val)
        if m:
            num = float(m.group(1))
            return str(int(num)) if num.is_integer() else str(num)

    if metric.endswith("_pct"):
        val = val.rstrip("%").strip()

    if metric == "branch":
        return _BRANCH_ALIASES.get(val, re.sub(r"[^a-z0-9]+", "_", val).strip("_"))

    if metric == "degree":
        return re.sub(r"[\.\s\-]+", "", val)

    if metric.startswith("has_") or metric in {"eligible_status", "is_verified"}:
        if val in _TRUE_PHRASES:
            return "true"
        if val in _FALSE_PHRASES:
            return "false"

    # Try canonicalizing plain numeric strings (e.g. "7.00" -> "7.0", "0.0" -> "0")
    try:
        num = float(val)
        if num.is_integer():
            return str(int(num))
        return f"{num:g}"
    except ValueError:
        return val


def normalize_value(metric: str, operator: str, raw: str) -> str:
    if operator in {"in", "not_in"}:
        parts = [p for p in re.split(r"[,;/|]+", raw) if p.strip()]
        normalized = sorted({_normalize_single_token(metric, p) for p in parts})
        return ",".join(normalized)
    return _normalize_single_token(metric, raw)


def _values_equivalent(metric: str, a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return _normalize_single_token(metric, a) == _normalize_single_token(metric, b)


def compare_rule(metric: str, operator: str, actual: str, expected: str) -> Optional[bool]:
    op = normalize_operator(operator)
    if op == "in":
        allowed = {_normalize_single_token(metric, p) for p in expected.split(",") if p.strip()}
        return _normalize_single_token(metric, actual) in allowed
    if op == "not_in":
        disallowed = {_normalize_single_token(metric, p) for p in expected.split(",") if p.strip()}
        return _normalize_single_token(metric, actual) not in disallowed

    # Numeric comparison first for ordering operators and equalities.
    try:
        a_num = float(actual)
        e_num = float(expected)
        if op == ">=":
            return a_num >= e_num - 1e-9
        if op == "<=":
            return a_num <= e_num + 1e-9
        if op == ">":
            return a_num > e_num + 1e-9
        if op == "<":
            return a_num < e_num - 1e-9
        if op == "==":
            return abs(a_num - e_num) < 1e-9
        if op == "!=":
            return abs(a_num - e_num) >= 1e-9
    except ValueError:
        pass

    # String comparison fallback for equality operators.
    if op == "==":
        return actual.strip().lower() == expected.strip().lower()
    if op == "!=":
        return actual.strip().lower() != expected.strip().lower()

    return None


def _run_stage2_engine(
    req: ContextWarRequest,
    tags: list[TaggedDocument],
) -> tuple[DecisionType, list[str], dict[str, Any]]:
    valid_ids = {d.id for d in req.documents}

    superseded_ids: set[str] = set()
    for t in tags:
        target = t.supersedes_or_corrects_id
        if (
            target
            and target in valid_ids
            and target != t.id
            and t.category in {DocCategory.policy_final, DocCategory.official_correction}
            and t.applies_to_drive
            and t.applies_to_student
        ):
            superseded_ids.add(target)

    # ---- Step A: Resolve active final policy document(s) ----
    candidate_policies = [
        t
        for t in tags
        if t.category == DocCategory.policy_final
        and t.applies_to_drive
        and t.id not in superseded_ids
    ]

    if len(candidate_policies) > 1:
        max_rank = max(p.authority_rank for p in candidate_policies)
        if any(p.authority_rank < max_rank for p in candidate_policies):
            for p in candidate_policies:
                if p.authority_rank < max_rank:
                    superseded_ids.add(p.id)
            candidate_policies = [p for p in candidate_policies if p.authority_rank == max_rank]

    if not candidate_policies:
        # No final policy found: cite pending notice or draft if present.
        fallback_ids = [
            t.id for t in tags if t.category == DocCategory.pending_notice and t.applies_to_drive
        ]
        if not fallback_ids:
            fallback_ids = [
                t.id for t in tags if t.category == DocCategory.policy_draft and t.applies_to_drive
            ]
        evidence = fallback_ids[:5] if fallback_ids else [req.documents[0].id]
        return (
            "insufficient_info",
            evidence,
            {
                "policy_ids": [],
                "superseded_ids": sorted(superseded_ids),
                "summary_reason": "No final authoritative placement policy found.",
                "evaluated_rules": [],
            },
        )

    # Collect rules from active final policy docs; detect conflicting policies on same metric.
    active_rules: list[tuple[str, str, str, str]] = []  # (policy_id, metric, op, val)
    seen_policy_rules: dict[tuple[str, str], tuple[str, str]] = {}
    for p in candidate_policies:
        for r in p.rules:
            metric = normalize_metric(r.metric)
            op = normalize_operator(r.operator)
            val = normalize_value(metric, op, r.value)
            key = (metric, op)
            if key in seen_policy_rules:
                prev_pid, prev_val = seen_policy_rules[key]
                if not _values_equivalent(metric, prev_val, val) and prev_pid != p.id:
                    return (
                        "insufficient_info",
                        [prev_pid, p.id],
                        {
                            "policy_ids": [p2.id for p2 in candidate_policies],
                            "superseded_ids": sorted(superseded_ids),
                            "summary_reason": (
                                f"Conflicting final policies ({prev_pid} vs {p.id}) "
                                f"for metric '{metric}'."
                            ),
                            "evaluated_rules": [],
                        },
                    )
                continue
            seen_policy_rules[key] = (p.id, val)
            active_rules.append((p.id, metric, op, val))

    policy_ids = [p.id for p in candidate_policies]

    # Collect pending notices (by metric and general).
    pending_by_metric: dict[str, list[str]] = {}
    general_pending_ids: list[str] = []
    for t in tags:
        if t.category == DocCategory.pending_notice and t.applies_to_student and t.applies_to_drive:
            if t.affected_metric:
                m = normalize_metric(t.affected_metric)
                pending_by_metric.setdefault(m, []).append(t.id)
            else:
                general_pending_ids.append(t.id)

    # ---- Step B: Resolve student facts (official_correction > official_record) ----
    # Group candidate facts by metric, separating corrections vs records.
    corrections_by_metric: dict[str, list[tuple[str, str, int]]] = {}
    records_by_metric: dict[str, list[tuple[str, str, int]]] = {}

    for t in tags:
        if not t.applies_to_student or t.id in superseded_ids:
            continue
        if t.category == DocCategory.official_correction:
            for f in t.facts:
                m = normalize_metric(f.fact_metric)
                if f.is_pending:
                    pending_by_metric.setdefault(m, []).append(t.id)
                    continue
                v = normalize_value(m, "==", f.fact_value)
                corrections_by_metric.setdefault(m, []).append((t.id, v, t.authority_rank))
        elif t.category == DocCategory.official_record:
            for f in t.facts:
                m = normalize_metric(f.fact_metric)
                if f.is_pending:
                    pending_by_metric.setdefault(m, []).append(t.id)
                    continue
                v = normalize_value(m, "==", f.fact_value)
                records_by_metric.setdefault(m, []).append((t.id, v, t.authority_rank))

    # Build effective fact resolution per metric.
    # For any metric covered by an official_correction, earlier official_record entries are overridden.
    effective_by_metric: dict[str, list[tuple[str, str]]] = {}
    all_fact_metrics = set(corrections_by_metric.keys()) | set(records_by_metric.keys())

    for m in all_fact_metrics:
        if m in corrections_by_metric:
            entries = corrections_by_metric[m]
            # Mark any official_record for this metric as superseded for UI clarity.
            for rec_id, _, _ in records_by_metric.get(m, []):
                # Only mark fully superseded if all its facts were overridden (check below).
                superseded_ids.add(rec_id)
        else:
            entries = records_by_metric[m]

        # If entries have strictly differing explicit authority ranks (e.g., dates), prefer highest rank.
        max_rank = max(rank for _, _, rank in entries)
        if any(rank < max_rank for _, _, rank in entries):
            for doc_id, _, rank in entries:
                if rank < max_rank:
                    superseded_ids.add(doc_id)
            entries = [(doc_id, val, rank) for doc_id, val, rank in entries if rank == max_rank]

        # Deduplicate equivalent values while preserving document order.
        deduped: list[tuple[str, str]] = []
        for doc_id, val, _ in entries:
            if any(_values_equivalent(m, existing_val, val) for _, existing_val in deduped):
                continue
            deduped.append((doc_id, val))
        effective_by_metric[m] = deduped

    # Clean up superseded_ids: if a multi-fact official_record still supplies an active fact for
    # another metric that was NOT corrected, keep it from being labeled fully superseded.
    actively_used_record_ids = {
        doc_id for entries in effective_by_metric.values() for doc_id, _ in entries
    }
    superseded_ids -= actively_used_record_ids

    # ---- Step C: Handle empty rule set ----
    if not active_rules:
        evidence = [policy_ids[0]] + general_pending_ids[:4]
        return (
            "insufficient_info",
            evidence,
            {
                "policy_ids": policy_ids,
                "superseded_ids": sorted(superseded_ids),
                "summary_reason": "Final policy did not expose any evaluable eligibility rules.",
                "evaluated_rules": [],
            },
        )

    # ---- Step D: Evaluate every rule deterministically ----
    evaluated_rules: list[EvaluatedRuleTrace] = []
    first_disqualifier: Optional[tuple[str, str, str]] = None  # (policy_id, disq_id, reason)
    first_conflict: Optional[tuple[str, str, str, str]] = None  # (policy_id, id1, id2, reason)
    missing_entries: list[tuple[str, str, list[str]]] = []  # (policy_id, metric, pending_ids)
    pass_proofs: list[tuple[str, str]] = []  # (policy_id, proof_id)

    for pid, metric, op, expected_val in active_rules:
        candidates = effective_by_metric.get(metric, [])
        metric_pending = list(dict.fromkeys(pending_by_metric.get(metric, [])))

        if not candidates:
            evaluated_rules.append(
                EvaluatedRuleTrace(
                    metric=metric,
                    operator=op,
                    expected_value=expected_val,
                    policy_id=pid,
                    actual_value=None,
                    status="missing",
                    source_ids=metric_pending,
                    note=(
                        f"Missing official record for '{metric}'."
                        + (f" Pending notice: {', '.join(metric_pending)}." if metric_pending else "")
                    ),
                )
            )
            missing_entries.append((pid, metric, metric_pending))
            continue

        if len(candidates) > 1:
            id1, val1 = candidates[0]
            id2, val2 = candidates[1]
            evaluated_rules.append(
                EvaluatedRuleTrace(
                    metric=metric,
                    operator=op,
                    expected_value=expected_val,
                    policy_id=pid,
                    actual_value=f"{val1} vs {val2}",
                    status="conflict",
                    source_ids=[id1, id2],
                    note=f"Equal-authority conflict on '{metric}': {id1} ({val1}) vs {id2} ({val2}).",
                )
            )
            if first_conflict is None:
                first_conflict = (
                    pid,
                    id1,
                    id2,
                    f"Conflicting equal-authority official records for '{metric}' ({id1} vs {id2}).",
                )
            continue

        fact_id, actual_val = candidates[0]
        outcome = compare_rule(metric, op, actual_val, expected_val)

        if outcome is True:
            evaluated_rules.append(
                EvaluatedRuleTrace(
                    metric=metric,
                    operator=op,
                    expected_value=expected_val,
                    policy_id=pid,
                    actual_value=actual_val,
                    status="pass",
                    source_ids=[fact_id],
                    note=f"Satisfied: {metric} ({actual_val}) {op} {expected_val}.",
                )
            )
            pass_proofs.append((pid, fact_id))
        elif outcome is False:
            evaluated_rules.append(
                EvaluatedRuleTrace(
                    metric=metric,
                    operator=op,
                    expected_value=expected_val,
                    policy_id=pid,
                    actual_value=actual_val,
                    status="fail",
                    source_ids=[fact_id],
                    note=f"Disqualified: {metric} ({actual_val}) fails {op} {expected_val}.",
                )
            )
            if first_disqualifier is None:
                first_disqualifier = (
                    pid,
                    fact_id,
                    f"Disqualified on '{metric}': official value '{actual_val}' fails requirement '{op} {expected_val}'.",
                )
        else:
            evaluated_rules.append(
                EvaluatedRuleTrace(
                    metric=metric,
                    operator=op,
                    expected_value=expected_val,
                    policy_id=pid,
                    actual_value=actual_val,
                    status="missing",
                    source_ids=[fact_id],
                    note=f"Could not deterministically compare '{actual_val}' {op} '{expected_val}'.",
                )
            )
            missing_entries.append((pid, metric, [fact_id]))

    # ---- Step E: Precedence Decision (Fail > Conflict > Missing > Pass) ----
    if first_disqualifier is not None:
        pid, disq_id, reason = first_disqualifier
        return (
            "ineligible",
            [pid, disq_id],
            {
                "policy_ids": policy_ids,
                "superseded_ids": sorted(superseded_ids),
                "summary_reason": reason,
                "evaluated_rules": evaluated_rules,
            },
        )

    if first_conflict is not None:
        pid, id1, id2, reason = first_conflict
        return (
            "insufficient_info",
            [pid, id1, id2],
            {
                "policy_ids": policy_ids,
                "superseded_ids": sorted(superseded_ids),
                "summary_reason": reason,
                "evaluated_rules": evaluated_rules,
            },
        )

    if missing_entries:
        evidence: list[str] = []
        # Include owning policy doc(s) first, then any relevant pending notice IDs.
        for pid, _, p_ids in missing_entries:
            if pid not in evidence:
                evidence.append(pid)
        for _, _, p_ids in missing_entries:
            for p_id in p_ids:
                if p_id not in evidence:
                    evidence.append(p_id)
        for g_id in general_pending_ids:
            if g_id not in evidence:
                evidence.append(g_id)
        missing_names = ", ".join(dict.fromkeys(m for _, m, _ in missing_entries))
        return (
            "insufficient_info",
            evidence,
            {
                "policy_ids": policy_ids,
                "superseded_ids": sorted(superseded_ids),
                "summary_reason": f"Missing verified official record(s) for: {missing_names}.",
                "evaluated_rules": evaluated_rules,
            },
        )

    # All rules passed -> eligible with minimal proof set [final_policy_id(s), ...proof_ids].
    evidence = []
    for pid, _ in pass_proofs:
        if pid not in evidence:
            evidence.append(pid)
    for _, proof_id in pass_proofs:
        if proof_id not in evidence:
            evidence.append(proof_id)

    return (
        "eligible",
        evidence,
        {
            "policy_ids": policy_ids,
            "superseded_ids": sorted(superseded_ids),
            "summary_reason": "All final policy eligibility criteria are satisfied by verified official records.",
            "evaluated_rules": evaluated_rules,
        },
    )


# ---------------------------------------------------------------------------
# Stage 3: Hard Guardrail Validator
# ---------------------------------------------------------------------------


def run_stage3_validate(
    req: ContextWarRequest,
    decision: str,
    raw_evidence: list[str],
) -> tuple[DecisionType, list[str]]:
    allowed_decisions: set[str] = {"eligible", "ineligible", "insufficient_info"}
    final_decision: DecisionType = (
        decision if decision in allowed_decisions else "insufficient_info"  # type: ignore[assignment]
    )

    valid_ids = {d.id for d in req.documents}
    deduped: list[str] = []
    for doc_id in raw_evidence:
        if doc_id in valid_ids and doc_id not in deduped:
            deduped.append(doc_id)

    if not deduped:
        deduped = [req.documents[0].id]

    return final_decision, deduped[:5]


def execute_pipeline(
    req: ContextWarRequest,
) -> tuple[ContextWarResponse, list[TaggedDocument], dict[str, Any]]:
    tags = run_stage1_extract(req)
    raw_decision, raw_evidence, meta = _run_stage2_engine(req, tags)
    final_decision, final_evidence = run_stage3_validate(req, raw_decision, raw_evidence)
    strict_response = ContextWarResponse(
        case_id=req.case_id,
        decision=final_decision,
        evidence=final_evidence,
    )
    return strict_response, tags, meta


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_demo_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Demo UI (static/index.html) not found.")
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    configured = bool(api_key and api_key != "your_gemini_api_key_here")
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "gemini_configured": configured,
    }


@app.post("/api/context-war", response_model=ContextWarResponse)
def grade_context_war(payload: ContextWarRequest) -> ContextWarResponse:
    strict_response, _, _ = execute_pipeline(payload)
    return strict_response


@app.post("/api/context-war/analyze", response_model=AnalyzeResponse, include_in_schema=False)
def analyze_context_war(payload: ContextWarRequest) -> AnalyzeResponse:
    strict_response, tags, meta = execute_pipeline(payload)
    cited_set = set(strict_response.evidence)
    superseded_set = set(meta["superseded_ids"])
    doc_text_by_id = {d.id: d.text for d in payload.documents}

    doc_traces: list[DocumentTrace] = []
    for t in tags:
        is_cited = t.id in cited_set
        is_superseded = t.id in superseded_set
        if is_cited:
            visual_group: Literal[
                "evidence", "superseded_or_draft", "noise", "pending", "official_other"
            ] = "evidence"
        elif t.category == DocCategory.unofficial_noise or not t.applies_to_drive or not t.applies_to_student:
            visual_group = "noise"
        elif t.category == DocCategory.policy_draft or is_superseded:
            visual_group = "superseded_or_draft"
        elif t.category == DocCategory.pending_notice:
            visual_group = "pending"
        else:
            visual_group = "official_other"

        doc_traces.append(
            DocumentTrace(
                id=t.id,
                text=doc_text_by_id.get(t.id, ""),
                category=t.category.value,
                visual_group=visual_group,
                is_cited=is_cited,
                is_superseded=is_superseded,
                supersedes_or_corrects_id=t.supersedes_or_corrects_id,
                applies_to_drive=t.applies_to_drive,
                applies_to_student=t.applies_to_student,
                rules=t.rules,
                facts=t.facts,
                reason=t.reason,
            )
        )

    return AnalyzeResponse(
        case_id=strict_response.case_id,
        decision=strict_response.decision,
        evidence=strict_response.evidence,
        policy_ids=meta["policy_ids"],
        superseded_ids=meta["superseded_ids"],
        summary_reason=meta["summary_reason"],
        evaluated_rules=meta["evaluated_rules"],
        documents=doc_traces,
        model=GEMINI_MODEL,
    )
