"""Deterministic routing, citation validation, and privacy separation."""

from __future__ import annotations

from typing import Any

from .models import (Citation, Clarity, Classification, IssueJudgement, Prediction,
                     SolvableByAI, Solution, TechnicalSolution, Telemetry, TriageOutput)

TECHNICAL_CLIENT_SUMMARY = "This has been sent to the technical team."
USEFUL_DETAILS = ["screen or task", "exact error message", "affected record number",
                  "steps to reproduce the issue"]
_GENERIC_FIELDS = {"subject", "description", "input", "input fields", "attachments", "record", "record id"}


def useful_missing_information(items: list[str]) -> list[str]:
    """Keep useful model requests; use a concrete default only when none were supplied."""
    selected = [item.strip() for item in items
                if item.strip() and item.strip().casefold() not in _GENERIC_FIELDS
                and not any(term in item.casefold() for term in ("subject", "description", "input field", "attachment field"))]
    return list(dict.fromkeys(selected)) if selected else list(USEFUL_DETAILS)


def make_prediction(ticket_id: str, triage: TriageOutput, issue_judgements: list[IssueJudgement],
                    retrieved_by_issue: list[list[dict[str, Any]]], all_sources: dict[str, dict[str, Any]],
                    private_by_id: dict[str, dict[str, Any]], telemetry: Telemetry,
                    ticket_error_codes: set[str] | None = None) -> Prediction:
    if not triage.solvable_by_ai:
        return Prediction(
            ticket_id=ticket_id,
            solvable_by_ai=SolvableByAI(value=False, confidence=round(0.8, 2), reason=triage.reason),
            clarity=Clarity(is_clear=triage.is_clear,
                            missing_information=useful_missing_information(triage.missing_information) if not triage.is_clear else [],
                            suggested_rewrite=triage.suggested_rewrite),
            classification=Classification(module=triage.module), requires_technical_team=False,
            visibility="manual", solution=None, technical_solution=None, citations=[],
            similar_ticket_ids=[], confidence=0.0, telemetry=telemetry,
        )

    judgments = {item.issue_index: item for item in issue_judgements if 0 <= item.issue_index < len(triage.issues)}
    supporting_by_issue: list[list[dict[str, Any]]] = []
    related_ticket_ids: list[str] = []
    issue_technical: list[bool] = []
    issue_outputs: list[tuple[str, list[str]]] = []
    citation_relevance: dict[str, float] = {}
    ticket_error_codes = ticket_error_codes or set()
    issue_confidence: list[float] = []

    for issue_index, retrieved in enumerate(retrieved_by_issue):
        judgement = judgments.get(issue_index)
        verdicts = {v.source_id: v.verdict for v in judgement.verdicts} if judgement else {}
        retrieved_map = {row["source_id"]: row for row in retrieved}
        supporting = [row for sid, row in retrieved_map.items()
                      if verdicts.get(sid) == "supports" and sid in all_sources]
        related = [row for sid, row in retrieved_map.items()
                   if verdicts.get(sid) in {"supports", "related"} and sid in all_sources]
        supporting_by_issue.append(supporting)
        related_ticket_ids.extend(row["source_id"] for row in related if row["kind"] == "ticket")
        technical = bool(judgement and judgement.software_fault) or any(
            all_sources[row["source_id"]].get("resolved_by_role") == "developer" for row in supporting
        )
        issue_technical.append(technical)
        if judgement and judgement.summary.strip():
            summary = judgement.summary.strip()
        else:
            summary = "We are not sure which supported steps apply yet."
        steps = list(judgement.steps) if judgement else []
        if not supporting:
            summary = "We are not sure which supported steps apply yet."
            if not steps:
                steps = ["Provide the exact error message and affected record.",
                         "Describe the steps to reproduce the issue and the current status."]
        elif not triage.is_clear:
            summary = "Please provide the missing information so support can confirm the right solution."
            missing = useful_missing_information(triage.missing_information)
            steps = [f"Please provide: {item}." for item in missing] + steps
        for row in supporting:
            citation_relevance[row["source_id"]] = max(citation_relevance.get(row["source_id"], 0.0),
                                                        float(row.get("similarity", 0.0)))
        if supporting:
            similarity = max(float(row.get("similarity", 0.0)) for row in supporting)
            code_match = any(ticket_error_codes.intersection(
                str(code).casefold() for code in all_sources[row["source_id"]].get("error_codes", [])
            ) for row in supporting)
            issue_confidence.append(min(1.0, 0.5 + (0.2 if code_match else 0.0) +
                                        0.2 * max(0.0, min(1.0, similarity)) +
                                        (0.1 if triage.is_clear else 0.0)))
        else:
            issue_confidence.append(0.2)
        issue_outputs.append((summary, steps))

    requires_technical = any(issue_technical)
    citations = [Citation(id=sid, source_type="ticket" if all_sources[sid].get("kind") == "ticket" else "module_note",
                          relevance=max(0.0, min(1.0, citation_relevance.get(sid, 0.0))), quote=None)
                 for sid in sorted(citation_relevance)]
    technical_solution = None
    if requires_technical:
        dev_sources = [row for issue_rows in supporting_by_issue for row in issue_rows
                       if all_sources[row["source_id"]].get("resolved_by_role") == "developer"]
        dev_sources = list({row["source_id"]: row for row in dev_sources}.values())
        causes = [private_by_id[row["source_id"]].get("root_cause", "") for row in dev_sources
                  if row["source_id"] in private_by_id and private_by_id[row["source_id"]].get("root_cause")]
        fixes = [step for row in dev_sources for step in private_by_id.get(row["source_id"], {}).get("resolution_steps", [])]
        if causes or fixes:
            technical_solution = TechnicalSolution(root_cause_hypothesis="; ".join(dict.fromkeys(causes)) or "No past fix was found; a developer should investigate the collected evidence.",
                                                   fix_steps=list(dict.fromkeys(fixes)))
        else:
            technical_solution = TechnicalSolution(
                root_cause_hypothesis="No past fix was found. A developer should inspect logs, affected record IDs, timestamps, and reproduction steps.",
                fix_steps=["Collect relevant application and job logs.", "Record affected IDs, timestamps, versions, and reproduction steps."],
            )

    summaries = [TECHNICAL_CLIENT_SUMMARY if issue_technical[i] else issue_outputs[i][0]
                 for i in range(len(issue_outputs))]
    steps = list(dict.fromkeys(step for i, (_, issue_steps) in enumerate(issue_outputs)
                               if not issue_technical[i] for step in issue_steps))
    summary = " ".join(dict.fromkeys(summaries))
    found_support = bool(citations)
    confidence = min(issue_confidence or [0.2])
    return Prediction(
        ticket_id=ticket_id,
        solvable_by_ai=SolvableByAI(value=True,
                                    confidence=round(0.85 if found_support else 0.65, 2), reason=triage.reason),
        clarity=Clarity(is_clear=triage.is_clear,
                        missing_information=useful_missing_information(triage.missing_information) if not triage.is_clear else [],
                        suggested_rewrite=triage.suggested_rewrite or ("Please describe what happened, the affected record or file, its current status, and the steps that reproduce the issue." if not triage.is_clear else None)),
        classification=Classification(module=triage.module), requires_technical_team=requires_technical,
        visibility="technical_restricted" if requires_technical else "direct",
        solution=Solution(summary=summary, steps=steps, audience="client"), technical_solution=technical_solution,
        citations=citations, similar_ticket_ids=list(dict.fromkeys(related_ticket_ids)),
        confidence=round(max(0.0, min(1.0, confidence)), 2), telemetry=telemetry,
    )
