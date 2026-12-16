"""Build a privacy-aware, searchable representation of the knowledge base."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

MODULE_FILES = {
    "finance": "finance.txt",
    "inventory": "inventory.txt",
    "sales": "sales.txt",
    "procurement": "procurement.txt",
    "hr_payroll": "hr_payroll.txt",
}
PRIVATE_MARKER = "Assigned developer only:"
ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,4}(?:-[A-Z]{2,6})?-\d{3}\b", re.IGNORECASE)


def _ticket_search_text(ticket: dict[str, Any]) -> str:
    fields = [ticket.get("subject", ""), ticket.get("description", ""), ticket.get("root_cause", ""),
              ticket.get("solution", ""), " ".join(ticket.get("resolution_steps", []) or []),
              " ".join(ticket.get("error_codes", []) or [])]
    return "\n".join(str(x) for x in fields if x)


def _ticket_public_text(ticket: dict[str, Any]) -> str:
    fields = [f"Subject: {ticket.get('subject', '')}", f"Description: {ticket.get('description', '')}"]
    codes = ticket.get("error_codes") or []
    if codes:
        fields.append("Error codes: " + ", ".join(codes))
    solution = ticket.get("solution", "")
    if ticket.get("resolved_by_role") == "developer":
        # Missing marker means the entire solution is private by default.
        solution = solution.split(PRIVATE_MARKER, 1)[0].strip() if PRIVATE_MARKER in solution else ""
    if solution:
        fields.append("Solution: " + solution)
    if ticket.get("resolved_by_role") != "developer":
        steps = ticket.get("resolution_steps") or []
        if steps:
            fields.append("Resolution steps: " + " | ".join(steps))
        if ticket.get("root_cause"):
            fields.append("Root cause: " + ticket["root_cause"])
    return "\n".join(fields)


def _module_chunks(path: Path) -> list[str]:
    """Split notes at blank lines and bullet lines while retaining paragraph text."""
    chunks: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            value = " ".join(x.strip() for x in paragraph if x.strip())
            if value:
                chunks.append(value)
            paragraph.clear()

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith(("- ", "* ", "• ")):
            flush()
            chunks.append(line[2:].strip())
        else:
            paragraph.append(line)
    flush()
    return chunks


def load_documents(tickets_path: str | Path, modules_dir: str | Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return indexable public docs and isolated private developer-ticket data."""
    tickets_file = Path(tickets_path)
    root = Path(modules_dir) if modules_dir else tickets_file.parent.parent / "modules"
    root = root.resolve()
    tickets = json.loads(tickets_file.read_text(encoding="utf-8"))
    documents: list[dict[str, Any]] = []
    private: list[dict[str, Any]] = []
    for ticket in tickets:
        code_text = " ".join(str(ticket.get(key) or "") for key in ("subject", "description", "attachments_text"))
        codes = list(dict.fromkeys([*(ticket.get("error_codes") or []), *(m.group(0) for m in ERROR_CODE_RE.finditer(code_text))]))
        doc = {
            "doc_id": ticket["ticket_id"], "source_id": ticket["ticket_id"], "kind": "ticket",
            "search_text": _ticket_search_text(ticket), "public_text": _ticket_public_text(ticket),
            "error_codes": codes,
        }
        documents.append(doc)
        if ticket.get("resolved_by_role") == "developer":
            private.append({"source_id": ticket["ticket_id"], "root_cause": ticket.get("root_cause", ""),
                            "resolution_steps": list(ticket.get("resolution_steps") or [])})
    for module, filename in MODULE_FILES.items():
        source_id = "MOD-" + module.upper()
        for ordinal, text in enumerate(_module_chunks(root / filename), start=1):
            documents.append({"doc_id": f"{source_id}#{ordinal:03d}", "source_id": source_id, "kind": "note",
                              "search_text": text, "public_text": text, "error_codes": []})
    documents.sort(key=lambda d: d["doc_id"])
    return documents, private


def ticket_records(tickets_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load source records for later deterministic rules (private data stays separate)."""
    records = json.loads(Path(tickets_path).read_text(encoding="utf-8"))
    return {row["ticket_id"]: row for row in records}
