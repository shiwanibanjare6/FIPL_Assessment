"""Small deterministic fakes shared by the no-key pipeline tests."""

from __future__ import annotations

from solution.config import Settings
from solution.models import (CandidateVerdict, IssueJudgement, JudgeOutput,
                             TriageIssue, TriageOutput)


class FakeSearch:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.queries = []

    def search(self, query, **kwargs):
        self.queries.append((query, kwargs))
        return list(self.results)


class FakeLLM:
    def __init__(self, *, verdict="supports", software_fault=False, summary="A grounded response.",
                 invented_id=None, solvable=True, is_clear=True):
        self.settings = Settings("", "fake-model", 0.17, 0.36, 10, 8000, 8, False, "")
        self.verdict = verdict
        self.software_fault = software_fault
        self.summary = summary
        self.invented_id = invented_id
        self.solvable = solvable
        self.is_clear = is_clear
        self.calls = []
        self.reservations = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def reserve_ticket(self, estimated_tokens):
        self.reservations.append(estimated_tokens)

    def usage_snapshot(self):
        from solution.llm import UsageSnapshot
        return UsageSnapshot(self.input_tokens, self.output_tokens, self.cost_usd)

    def complete(self, *, stage, system_prompt, user_prompt, response_model, deadline=None,
                 response_repair=None):
        self.calls.append((stage, system_prompt, user_prompt))
        self.input_tokens += 20
        self.output_tokens += 10
        if stage == "triage":
            return TriageOutput(solvable_by_ai=self.solvable, reason="A routine ERP support request.",
                                is_clear=self.is_clear,
                                missing_information=[] if self.is_clear else ["screen or task", "exact error message",
                                                                            "record number", "reproduction steps"],
                                suggested_rewrite=None, module="other",
                                issues=[TriageIssue(summary="reported issue", search_query="general support issue")])
        payload = self.parse_prompt(user_prompt)
        issue_judgements = []
        for issue in payload.get("issues", []):
            ids = [self.invented_id] if self.invented_id else issue.get("candidate_ids", [])
            verdicts = [CandidateVerdict(source_id=sid, verdict=self.verdict) for sid in ids]
            issue_judgements.append(IssueJudgement(issue_index=issue["issue_index"], verdicts=verdicts,
                                                    summary=self.summary, steps=["A model supplied step."],
                                                    software_fault=self.software_fault))
        return JudgeOutput(issues=issue_judgements)

    @staticmethod
    def parse_prompt(prompt):
        import json
        try:
            return json.loads(prompt.split("\n", 1)[1])
        except Exception:
            return {}
