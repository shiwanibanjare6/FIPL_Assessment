"""Explicit role views and automatic checks against developer-only ticket text."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .kb import PRIVATE_MARKER
from .rules import TECHNICAL_CLIENT_SUMMARY

_PRIVATE_MARKERS = re.compile(
    r"\b(?:[A-Z]{2,}(?:_[A-Z0-9]+)+|[A-Z]{2,}(?:[-.][A-Z0-9]+){1,}|"
    r"(?:[a-z0-9]+-){2,}[a-z0-9]+)\b"
)


class PrivacyError(ValueError):
    """A view is invalid or contains a known developer-only value."""


def _public_solution(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {key: value[key] for key in ("summary", "steps", "audience") if key in value}


def build_view(prediction: dict[str, Any], *, role: str, user: str = "",
               assigned_to: str = "") -> dict[str, Any]:
    """Build a role-specific response from an allowlist; never copy prediction wholesale."""
    if role not in {"client", "support", "functional", "developer"}:
        raise PrivacyError("Unknown viewer role.")
    technical = prediction.get("requires_technical_team") is True
    view = {
        "ticket_id": prediction.get("ticket_id"),
        "module": prediction.get("classification", {}).get("module", "other"),
        "clarity": {
            key: prediction.get("clarity", {}).get(key)
            for key in ("is_clear", "missing_information", "suggested_rewrite")
        },
        "solution": _public_solution(prediction.get("solution")),
    }
    if technical:
        view["escalated_to_technical_team"] = True
    if role == "client":
        return view

    view["technical_flag"] = technical
    view["technical_summary"] = TECHNICAL_CLIENT_SUMMARY if technical else "No technical escalation required."
    if (role == "developer" and user and assigned_to and user == assigned_to):
        view["technical_solution"] = prediction.get("technical_solution") if technical else None
    return view


def private_terms(tickets_path: str | Path = "data/tickets/past_tickets.json") -> set[str]:
    """Derive private phrases and distinctive technical identifiers from source data."""
    rows = json.loads(Path(tickets_path).read_text(encoding="utf-8"))
    terms: set[str] = set()
    for ticket in rows:
        if ticket.get("resolved_by_role") != "developer":
            continue
        fields = [ticket.get("root_cause", ""), *(ticket.get("resolution_steps") or [])]
        solution = str(ticket.get("solution", ""))
        fields.extend(solution.split(PRIVATE_MARKER, 1)[1:])
        for field in fields:
            text = str(field).strip()
            if len(text) >= 18:
                terms.add(text.casefold())
            terms.update(match.group(0).casefold() for match in _PRIVATE_MARKERS.finditer(text))
    return terms


def find_private_leaks(value: Any, *, tickets_path: str | Path = "data/tickets/past_tickets.json") -> list[str]:
    """Return matching terms for trusted tests; callers must not display these matches."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).casefold()
    return sorted(term for term in private_terms(tickets_path) if term and term in encoded)


def check_view_privacy(view: dict[str, Any], *, tickets_path: str | Path = "data/tickets/past_tickets.json") -> None:
    if find_private_leaks(view, tickets_path=tickets_path):
        # Do not echo matching private data in the error message or CLI output.
        raise PrivacyError("View blocked because it contains developer-only information.")
