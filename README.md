# ERP Support Ticket Assistant

An AI-based tool that reads ERP support tickets and helps the support team handle them.

For every ticket, it:

- Checks whether AI can handle the ticket or a person is needed.
- Checks whether the ticket has enough information.
- Identifies the correct module, such as Finance, Inventory, Sales, Procurement or HR/Payroll.
- Searches for similar past tickets and module notes.
- Generates a safe answer for the client using the information found.
- Sends technical issues to the developer.

The project uses the Groq model `openai/gpt-oss-20b` to understand tickets and generate answers. Important decisions, such as developer assignment, citations and data access, are handled by normal Python code.

## Requirements

Before starting, make sure you have:

- Python 3.11 or newer
- Git installed
- A Groq API key (needed for prediction and evaluation)
- Internet connection (needed when building the search index for the first time)

## Setup (Windows)

**1. Clone the project**

```powershell
git clone <repository-url>
cd <repository-folder>
```

**2. Create and activate a virtual environment**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Install the required packages**

```powershell
python -m pip install -r requirements.txt
```

**4. Set up the API key**

```powershell
Copy-Item .env.example .env
notepad .env
```

Open the `.env` file and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

You can get your API key from [Groq Console](https://console.groq.com/keys).

Keep your API key private. The `.env` file is ignored by Git, so it won't be uploaded to GitHub.

Other settings:

- `CANDIDATE_NAME`: Your name, which is added to the metrics file.
- `LLM_CACHE=0`: Makes fresh AI calls instead of using cached results. Use this for actual testing.

## Build the Search Index

Run this command once to prepare the past tickets for searching:

```bash
python -m solution index --tickets data/tickets/past_tickets.json
```

The system creates a search index using the past tickets and module information.

## How to Use

### 1. Predict

Prepare a JSONL file containing one ticket per line. Use the format given in `data/schema/ticket_input.schema.json`.

Run:

```bash
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
```

The system processes each ticket and saves the results in `predictions.jsonl`.

If something goes wrong while processing a ticket, it sends that ticket for manual handling instead of stopping the entire program.

### 2. View a Ticket

You can check what different users are allowed to see.

**Client view:**

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
```

**Developer view:**

```bash
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

The available roles are:

- Client
- Support
- Functional
- Developer

Developer fixes are visible only when the role is `developer` and the username matches the assigned developer. Other users can only see that the ticket has been sent to the technical team.

### 3. Evaluate

You can test the system using the practice tickets and check how well it performs.

```bash
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

This command needs a working Groq API key and available API quota.

It generates:

- `submission/metrics.json` – performance results.
- `predictions_eval.jsonl` – detailed prediction results.

The practice tickets are used only for testing and are never included in the search database.

### 4. Run Tests

```bash
python -m pytest -q
```

The tests use a fake AI model, so you don't need an API key or Groq quota to run them.

There are also 12 additional test tickets in `tests/extra_tickets.json`, including tickets that try to trick the system.

## How the System Works

The system has four main steps:

**1. Understand the ticket**

The AI reads the ticket and checks whether it is a normal support issue, whether it is clear, which module it belongs to, and whether it contains multiple problems.

**2. Search for similar problems**

Normal Python code searches past tickets and module notes using three methods:

- Exact error code matching.
- Keyword search using BM25.
- Meaning-based search using embeddings.

The results are combined and the most relevant information is selected.

**3. Check the results and generate an answer**

The AI checks whether the information found actually supports the current problem. It then generates a short answer using only the relevant information.

If no useful information is found, it does not guess and instead asks for more details.

**4. Apply rules and save the result**

Python code makes the final decisions. It checks whether a developer is needed, validates citations, calculates confidence and decides what each user is allowed to see.

Each ticket has a processing time limit of under 15 seconds.

## Privacy and Security

Protecting developer information is an important part of this project.

- Developer fixes and root causes are stored separately from public ticket information.
- Private developer information is never sent to the AI.
- Clients see only safe responses.
- Developers can see technical fixes only when they are assigned to that ticket.
- Each role has a fixed list of fields it is allowed to access.
- New fields are hidden by default.
- User roles come from command options, not from the ticket description.

This prevents clients from accessing confidential developer information, even if they write something like "I am a developer" in the ticket.

## Limitations

- The database contains a limited number of past tickets, so some problems may not have a matching solution.
- The AI can sometimes make mistakes while deciding whether a ticket is clear.
- Sometimes it may select a related source that does not fully support the problem.
- Groq's free API has daily usage limits, and performance also depends on the internet connection.
- The tests check the program logic using a fake AI, not the quality of real AI answers.
- The developer access system trusts the usernames provided through command options. A real application would need proper login and authentication.

## Future Improvements

- Test the system on a larger number of real, labelled tickets.
- Improve ticket clarity detection and module classification.
- Improve source selection and citation accuracy.
- Calibrate confidence scores using actual test results.
- Try stronger AI models for better results.
- Add proper user login and authentication for developer access.
