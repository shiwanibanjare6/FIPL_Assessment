"""Validated ticket, model response, and prediction structures."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ModuleName = Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ticket(StrictModel):
    ticket_id: str = Field(pattern=r"^T-[0-9]{4,6}$")
    created_at: datetime
    client_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3", "P4"] | None = None
    module: str | None = None
    attachments_text: str | None = None

    @field_validator("priority", mode="before")
    @classmethod
    def priority_cannot_be_null(cls, value):
        if value is None:
            raise ValueError("priority may be omitted, but cannot be null")
        return value


class TriageIssue(StrictModel):
    summary: str
    search_query: str


class TriageOutput(StrictModel):
    solvable_by_ai: bool
    reason: str = Field(max_length=400)
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None
    module: ModuleName
    issues: list[TriageIssue]

    @field_validator("issues")
    @classmethod
    def issue_count(cls, value: list[TriageIssue]) -> list[TriageIssue]:
        if not 1 <= len(value) <= 3:
            raise ValueError("triage must return between one and three issues")
        return value


class CandidateVerdict(StrictModel):
    source_id: str
    verdict: Literal["supports", "related", "unrelated"]


class IssueJudgement(StrictModel):
    issue_index: int = Field(ge=0)
    verdicts: list[CandidateVerdict]
    summary: str
    steps: list[str]
    software_fault: bool


class JudgeOutput(StrictModel):
    issues: list[IssueJudgement]


class SolvableByAI(StrictModel):
    value: bool
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=400)


class Clarity(StrictModel):
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None


class Classification(StrictModel):
    module: ModuleName


class Solution(StrictModel):
    summary: str
    steps: list[str]
    audience: Literal["client", "functional", "support", "developer"]


class TechnicalSolution(StrictModel):
    root_cause_hypothesis: str
    fix_steps: list[str]
    affected_components: list[str] = Field(default_factory=list)


class Citation(StrictModel):
    id: str
    source_type: Literal["ticket", "module_note"]
    relevance: float = Field(ge=0, le=1)
    quote: str | None


class Telemetry(StrictModel):
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


class Prediction(StrictModel):
    ticket_id: str
    solvable_by_ai: SolvableByAI
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Solution | None
    technical_solution: TechnicalSolution | None
    citations: list[Citation]
    similar_ticket_ids: list[str]
    confidence: float = Field(ge=0, le=1)
    telemetry: Telemetry
    debug: dict[str, object] | None = None
