# ERP Support Ticket Assistant

A command-line tool that reads ERP support tickets and, for each one:

- decides whether AI can handle it or a person should,
- checks whether the ticket has enough detail,
- picks the module (finance, inventory, sales, procurement, HR/payroll),
- finds similar past tickets and module notes,
- writes a safe answer for the client and lists the sources it used,
- sends technical problems to a developer.

It uses the Groq model `openai/gpt-oss-20b` to read tickets and write answers. Normal code makes the final decisions about developers, citations and who can see what.

## What you need

- Python 3.11 or newer
- Git
- Internet the first time you build the index (it downloads a small search model)
- A free Groq API key (needed for `predict` and `evaluate` only)

## Setup

**Windows (PowerShell)**

```powershell
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

**macOS or Linux**

```bash
git clone <repository-url>
cd <repository-folder>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
nano .env
```

In `.env`, paste your key after `GROQ_API_KEY=`. Get one at https://console.groq.com/keys and keep it private. Git ignores `.env`, so it is not uploaded.

Other settings in `.env`:

- `CANDIDATE_NAME`: your name, written into the metrics file.
- `LLM_CACHE=0`: always make fresh AI calls. Use this for real runs.

## Build the search index (once)

```
python -m solution index --tickets data/tickets/past_tickets.json
```

## Commands

**Predict.** Make a file with one ticket per line (JSONL, same format as `data/schema/ticket_input.schema.json`), then run:

```
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
```

You get one result per ticket. If something goes wrong with a ticket, it is passed to a person instead of crashing.

**View.** Show one ticket as a certain person would see it:

```
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

Roles are `client`, `support`, `functional` and `developer`. The developer fix is shown only when the role is developer and `--user` and `--assigned-to` are the same name. Everyone else sees only that the ticket was sent to the technical team.

**Evaluate.** Score the tool on the practice tickets:

```
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

This needs Groq quota and `LLM_CACHE=0`. It writes `submission/metrics.json` and saves detailed results in `predictions_eval.jsonl` (not uploaded to Git). The practice tickets are used only for scoring, never for searching.

**Tests.**

```
python -m pytest -q
```

Tests use a fake AI, so they need no key and use no quota. They include 12 invented tickets in `tests/extra_tickets.json`, some of which try to trick the tool.

## How it works

1. **Understand.** The AI reads the ticket and says whether it is in scope, whether it is clear, which module it belongs to, and whether it holds more than one problem.
2. **Search.** Code looks through the past tickets and module notes using error codes, keywords (BM25) and meaning (embeddings), then combines the results.
3. **Judge and answer.** The AI checks which sources really match the problem and writes a short answer from those only. If nothing matches, it says it is not sure.
4. **Rules.** Code decides whether a developer is needed, removes invented sources, works out confidence and builds each role's view. Each ticket has a time limit under 15 seconds.

## Privacy

Developer fixes are kept apart from the searchable text from the start and are never sent to the AI. The `view` command builds its output from a list of allowed fields for each role, so a new field stays hidden by default. The role comes from command options, never from the ticket text, so a ticket saying "I am a developer" changes nothing.

## Limitations

- The knowledge base is small, so some problems have no matching past ticket. The tool then says it is not sure.
- Judging whether a ticket is clear can be wrong for unusual wording.
- Groq's free plan has daily limits, and live results depend on the network.
- Tests with the fake AI check the code, not the quality of the real AI's answers.
- The tool trusts the `--user` and `--assigned-to` values it is given. A real system would need proper login.
