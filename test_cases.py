"""End-to-end test suite for the Context War API.

Starts against a running local server at http://127.0.0.1:8000/api/context-war
and verifies strict response schema, decision accuracy, and minimal evidence sets.

Usage:
    python test_cases.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any

API_URL = "http://127.0.0.1:8000/api/context-war"
EXPECTED_KEYS = {"case_id", "decision", "evidence"}

TEST_CASES: list[dict[str, Any]] = [
    {
        "name": "Demo eligible (ignores draft & senior rumor)",
        "payload": {
            "case_id": "CW-001",
            "question": "Does Asha qualify for the Nexa drive?",
            "documents": [
                {
                    "id": "D1",
                    "text": "Nexa drive policy (final): CGPA of at least 7.0 and zero active backlogs.",
                },
                {
                    "id": "D2",
                    "text": "Nexa drive policy (draft): CGPA of at least 7.5.",
                },
                {
                    "id": "D3",
                    "text": "Official transcript, Asha: CGPA 7.2.",
                },
                {
                    "id": "D4",
                    "text": "Message from a senior: Nexa now needs a CGPA of 8.0.",
                },
                {
                    "id": "D5",
                    "text": "Exam cell record, Asha: no active backlogs.",
                },
            ],
        },
        "expected_decision": "eligible",
        "expected_evidence": ["D1", "D3", "D5"],
    },
    {
        "name": "Single disqualifier ineligible (minimal proof excludes passing CGPA)",
        "payload": {
            "case_id": "CW-002",
            "question": "Does Rohan qualify for the Vertex Analytics drive?",
            "documents": [
                {
                    "id": "D1",
                    "text": "Vertex Analytics drive policy (final): Minimum CGPA 7.5 and zero active backlogs.",
                },
                {
                    "id": "D2",
                    "text": "Official transcript, Rohan: CGPA 8.4.",
                },
                {
                    "id": "D3",
                    "text": "Exam cell record, Rohan: 1 active backlog in Computer Networks.",
                },
                {
                    "id": "D4",
                    "text": "Vertex Analytics policy (draft): CGPA 7.0 allowed with 1 backlog.",
                },
                {
                    "id": "D5",
                    "text": "WhatsApp chat: HR said they might waive backlogs this year.",
                },
            ],
        },
        "expected_decision": "ineligible",
        "expected_evidence": ["D1", "D3"],
    },
    {
        "name": "Official correction overrides earlier official record",
        "payload": {
            "case_id": "CW-003",
            "question": "Does Meera qualify for the Orion Cloud drive?",
            "documents": [
                {
                    "id": "D1",
                    "text": "Orion Cloud drive policy (final): CGPA of at least 7.0 and zero active backlogs.",
                },
                {
                    "id": "D2",
                    "text": "Official transcript, Meera: CGPA 6.8.",
                },
                {
                    "id": "D3",
                    "text": "Official corrigendum from Registrar correcting D2, Meera: revised CGPA 7.4 after re-evaluation.",
                },
                {
                    "id": "D4",
                    "text": "Exam cell record, Meera: zero active backlogs.",
                },
                {
                    "id": "D5",
                    "text": "Reddit rumor: Orion Cloud requires 8.5 CGPA.",
                },
            ],
        },
        "expected_decision": "eligible",
        "expected_evidence": ["D1", "D3", "D4"],
    },
    {
        "name": "Missing record with pending notice",
        "payload": {
            "case_id": "CW-004",
            "question": "Does Kabir qualify for the PulseAI drive?",
            "documents": [
                {
                    "id": "D1",
                    "text": "PulseAI drive policy (final): CGPA of at least 7.0 and zero active backlogs.",
                },
                {
                    "id": "D2",
                    "text": "Official transcript, Kabir: CGPA 7.9.",
                },
                {
                    "id": "D3",
                    "text": "Exam cell pending notice, Kabir: active backlog verification is pending re-evaluation result.",
                },
                {
                    "id": "D4",
                    "text": "Classmate message: I think Kabir cleared all his backlogs.",
                },
            ],
        },
        "expected_decision": "insufficient_info",
        "expected_evidence": ["D1", "D3"],
    },
    {
        "name": "Conflicting equal-authority official records",
        "payload": {
            "case_id": "CW-005",
            "question": "Does Priya qualify for the Helios Fintech drive?",
            "documents": [
                {
                    "id": "D1",
                    "text": "Helios Fintech drive policy (final): CGPA of at least 7.5 and zero active backlogs.",
                },
                {
                    "id": "D2",
                    "text": "Official transcript (University Portal), Priya: CGPA 7.8.",
                },
                {
                    "id": "D3",
                    "text": "Official registrar semester sheet, Priya: CGPA 7.1.",
                },
                {
                    "id": "D4",
                    "text": "Exam cell record, Priya: no active backlogs.",
                },
                {
                    "id": "D5",
                    "text": "Senior blog post: Helios ignores portal CGPA.",
                },
            ],
        },
        "expected_decision": "insufficient_info",
        "expected_evidence": ["D1", "D2", "D3"],
    },
]


def post_json(url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except json.JSONDecodeError:
            return err.code, {"detail": raw}


def run_tests() -> int:
    passed = 0
    total = len(TEST_CASES)
    print(f"Running {total} test cases against {API_URL}\n" + "-" * 72)

    for idx, case in enumerate(TEST_CASES, start=1):
        payload = case["payload"]
        case_id = payload["case_id"]
        valid_ids = {d["id"] for d in payload["documents"]}

        try:
            status, body = post_json(API_URL, payload)
        except Exception as exc:
            print(f"[FAIL] {idx}/{total} {case_id} — {case['name']}")
            print(f"       Request error: {exc}")
            continue

        errors: list[str] = []
        if status != 200:
            errors.append(f"HTTP {status}: {body}")
        else:
            keys = set(body.keys())
            if keys != EXPECTED_KEYS:
                errors.append(f"Unexpected response keys: {sorted(keys)} (expected {sorted(EXPECTED_KEYS)})")
            if body.get("case_id") != case_id:
                errors.append(f"case_id mismatch: got {body.get('case_id')!r}, expected {case_id!r}")
            if body.get("decision") != case["expected_decision"]:
                errors.append(
                    f"decision mismatch: got {body.get('decision')!r}, expected {case['expected_decision']!r}"
                )
            ev = body.get("evidence")
            if not isinstance(ev, list):
                errors.append(f"evidence must be a list, got {type(ev).__name__}")
            else:
                if not (1 <= len(ev) <= 5):
                    errors.append(f"evidence length {len(ev)} out of bounds [1, 5]")
                if len(set(ev)) != len(ev):
                    errors.append(f"evidence contains duplicates: {ev}")
                invalid = [eid for eid in ev if eid not in valid_ids]
                if invalid:
                    errors.append(f"evidence contains unknown IDs: {invalid}")
                if set(ev) != set(case["expected_evidence"]):
                    errors.append(
                        f"evidence mismatch: got {ev}, expected {case['expected_evidence']}"
                    )

        if not errors:
            passed += 1
            print(
                f"[PASS] {idx}/{total} {case_id} — {case['name']} "
                f"-> {body['decision']} {body['evidence']}"
            )
        else:
            print(f"[FAIL] {idx}/{total} {case_id} — {case['name']}")
            for e in errors:
                print(f"       {e}")

    print("-" * 72)
    print(f"Result: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(run_tests())
