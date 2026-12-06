# SMA Mentor Clean Code

**A multi-agent system that reviews student code against Clean Code principles, running 100% locally.**

Three LLM agents (Analyzer, Reviewer, Optimizer) are orchestrated by an n8n workflow. They ground their feedback in Clean Code course material through RAG (Qdrant), and a small MCP-style tool server stores every review in SQLite so a student's progress can be tracked over time. No paid API: the LLM runs on [Ollama](https://ollama.com).

Built for the *Agentic AI / Multi-Agent Systems* course at EMSI by Ayman Hammouch and Jalal Zrioual.

---

## How it works

```
Code submitted (webhook)
   └─> Router agent ── validates the input
         └─> Analyzer agent  ── finds Clean Code issues (naming, functions, duplication…)
               └─> Reviewer agent  ── checks and prioritises the findings, using RAG on course material
                     └─> Optimizer agent ── proposes a refactored version (+ human-in-the-loop check)
                           └─> MCP tool server ── saves the review in SQLite
                                 └─> Final report returned to the student
```

Every agent answers in JSON, and each answer is validated before the next agent runs, so a malformed LLM output never propagates down the pipeline.

## Components

| Path | What it does |
| --- | --- |
| `n8n-workflows/sma_main_workflow.json` | The main n8n pipeline: webhook, router, the 3 agents, JSON validation, saving, final report |
| `source/mcp_server.py` | FastAPI tool server exposed to the agents: `search_knowledge_base` (RAG in Qdrant), `save_review_to_db`, `get_student_history`, `export_csv` |
| `source/rag_ingest.py` | Extracts the course PDFs, chunks them, embeds them with Ollama and indexes them in Qdrant |
| `source/test_agents.py` | Runs the three agents on test cases and saves the results as JSON |
| `dashboard.html` | Dashboard to browse the reviews |
| `docker-compose.yml` | Qdrant + n8n |

## Tech stack

Python, FastAPI, n8n, Ollama (open-source LLMs), Qdrant (vector database), SQLite, Docker.

## Quick start

```bash
git clone https://github.com/Aymanhamm/sma-mentor-clean-code.git
cd sma-mentor-clean-code

# 1. Start Qdrant and n8n
docker compose up -d

# 2. Pull a local model
ollama pull mistral

# 3. Install the Python dependencies and configure
cd source
pip install -r requirements.txt
cp .env.example .env

# 4. Index your Clean Code course PDFs (put them in ../docs/)
python rag_ingest.py

# 5. Start the tool server
python mcp_server.py
```

Then import `n8n-workflows/sma_main_workflow.json` into n8n (http://localhost:5678) and activate it.

> The course PDFs used for RAG are not included in this repository because of copyright. Add your own documents to `docs/`.

## Authors

- Ayman Hammouch – [portfolio](https://aymanhamm.github.io) · [GitHub](https://github.com/Aymanhamm)
- Jalal Zrioual
