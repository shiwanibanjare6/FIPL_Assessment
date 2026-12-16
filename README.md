# ERP Support Ticket Assistant

A command-line assistant that classifies ERP support tickets, retrieves relevant past tickets and module notes, and produces grounded answers. Groq's `openai/gpt-oss-20b` model handles triage and evidence judging; local rules enforce routing, citations, and privacy.

## Requirements

- Python 3.11 or 3.12
- Git
- Network access for the first local embedding-model download during index creation
- A Groq API key for `predict` and `evaluate`

## Setup from a fresh clone

### Windows PowerShell

```powershell
git clone <repository-url> erp-ticket-assistant
cd erp-ticket-assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

### macOS or Linux

```bash
git clone <repository-url> erp-ticket-assistant
cd erp-ticket-assistant
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
${EDITOR:-nano} .env
```

Get a key from the [Groq Console](https://console.groq.com/keys), then set `GROQ_API_KEY` in `.env`. Keep the key private; `.env` is ignored by Git. The default model, request limits, timeout, list prices, and cache setting are in `.env.example`. Set `CANDIDATE_NAME` if you want it included in generated metrics. `LLM_CACHE=0` disables response caching; use it for a fresh run.

Build the local index once after setup:

```bash
python -m solution index --tickets data/tickets/past_tickets.json
```

The index is local and ignored by Git. FastEmbed downloads `BAAI/bge-small-en-v1.5` on first use if it is not cached.

## Commands

### Predict tickets

Create a UTF-8 JSONL file with one ticket object per line, matching `data/schema/ticket_input.schema.json`, then run:

```bash
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
```

The command writes one schema-shaped prediction per input line. For example, `examples/prediction.example.json` shows the output structure. No API key is written to predictions.

### View a prediction by role

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

The developer fix is included only when both developer names are present and equal. Client, support, functional, and unassigned developer views use an explicit field allowlist.

### Evaluate the practice set

```bash
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

Evaluation requires `LLM_CACHE=0` and available Groq quota. It writes the required metrics file and keeps per-ticket predictions in the ignored root-level `predictions_eval.jsonl`. Practice tickets are measurement data only; they are not indexed.

### Run tests

```bash
python -m pytest -q
```

The suite uses a fake model and does not require a Groq key or make provider calls. Additional invented ticket cases, including prompt-injection attempts, are in `tests/extra_tickets.json` and are exercised by the fake-model tests.

## Design and privacy

The knowledge base has a local search representation and a public prompt representation. BM25 and local embedding similarity are combined for retrieval; matching error-code sources are also considered. Retrieved chunks sharing a module-note citation are merged. The model sees only public candidate text. For developer-resolved tickets, root causes and developer-only steps are isolated from the searchable public text and prompts.

The pipeline separates triage from evidence judging. Triage can split a ticket into issues and classify the main module. The judge compares each issue with a bounded set of retrieved candidates. Application rules remove unsupported IDs, downgrade weak same-code matches, calculate confidence, and build role-specific views. Groq requests use strict structured output with local validation and one bounded retry. Each ticket has a deadline below 15 seconds.

## Limitations

- Quality depends on the small synthetic/anonymised knowledge base and retrieval ranking; no source means the assistant must remain uncertain.
- Module and clarity overrides are general text rules and may miss unusual phrasing. Human review remains appropriate for ambiguous or high-impact cases.
- The embedding model must be available locally or downloaded during index creation.
- Groq rate limits and network availability can interrupt live processing. Fake-model tests verify code behavior, not live provider quality or quota.
- `submission/report.md` is intentionally left for the candidate to write.
