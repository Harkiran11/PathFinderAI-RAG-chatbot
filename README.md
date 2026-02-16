# PathFinderAI RAG Chatbot

An agentic career assistant for McMaster engineering students. It answers questions from university career documents, salary datasets, and live job APIs, then returns the answer with citations and the agent trace that produced it.

**[Live interactive demo](https://harkiran11.github.io/PathFinderAI-RAG-chatbot/)** | [Full Python service setup](#run-locally)

The hosted demo replays recorded answers and agent traces from this service. Run the Python app locally for live retrieval over the indexed PDF and optional Adzuna API calls.

![PathFinderAI salary answer and trace](docs/demo.jpg)

<details>
<summary>Job search answer and trace (click to view)</summary>

![PathFinderAI jobs answer](docs/demo-jobs.jpg)

</details>

## What It Does

The system combines a LangGraph state workflow with semantic vector retrieval and tool calling. Each question moves through three nodes:

1. **Retrieve**: sentence-chunked career documents are embedded into a sparse TF-IDF vector index with synonym expansion and bigram features.
2. **Route tools**: the agent classifies intent (salary, jobs, program), carries role context across turns, and calls the salary dataset, the job search tool, or the live Adzuna API when credentials are configured.
3. **Compose answer**: a grounded response is assembled from the tool result and retrieved document excerpts, with source citations.

Multi-turn history is passed into the workflow so follow-up questions such as "what about jobs?" keep the role from the previous turn.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `src/pathfinder/agent.py` | LangGraph state graph, intent routing, grounded answer composition |
| `src/pathfinder/store.py` | Sparse vector index, IDF weighting, cosine search |
| `src/pathfinder/ingest.py` | PDF and text chunking, index build |
| `src/pathfinder/tools.py` | Salary lookup, sample jobs, Adzuna live job API |
| `src/pathfinder/app.py` | FastAPI endpoints and static UI |
| `src/pathfinder/static/` | Chat interface with sources and agent trace panel |
| `workflows/` | Original n8n workflows for PGVector, Gemini embeddings, and Adzuna |
| `data-sources/` | McMaster career PDF plus bundled salary and job datasets |
| `scripts/eval_retrieval.py` | Labeled retrieval relevance and latency benchmark |
| `tests/` | Pytest suite covering the vector store, tools, agent, and API |

## Run Locally

Python 3.11 or newer is required.

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate

python -c "from pathfinder.ingest import ingest_path; print(ingest_path('data-sources', '.pathfinder/index.json'))"
uvicorn pathfinder.app:app --reload
```

Open `http://localhost:8000`.

The UI shows the index status, sample prompts, cited answers, and a trace panel with the intent, sources, and tool output for each reply.

### Optional live job API

Copy `.env.example` to `.env` and set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` to enable live job postings through `GET /api/jobs/live` and the jobs tool. Without credentials the tool falls back to the bundled sample jobs dataset.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Index status and chunk count |
| `POST` | `/api/ingest` | Rebuild the vector index from `data-sources/` |
| `POST` | `/api/chat` | Run the LangGraph agent with optional conversation history |
| `GET` | `/api/jobs/live` | Query live postings from Adzuna when configured |

Example request:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the salary range for a data engineer in Canada?"}'
```

## Evaluation and Tests

```bash
pytest -q
python scripts/eval_retrieval.py
```

On the bundled 129-chunk index, the labeled 20-query evaluation set gives 100% relevance@3 (20/20) with a mean retrieval latency of ~5.4 ms and p95 of ~5.6 ms. This exceeds the 95% relevance and sub-second latency targets. The local sparse embedding path runs with no API key. Setting `OPENAI_API_KEY` enables hosted model integration if desired.

## Architecture Notes

The original n8n workflows in `workflows/` use Google Gemini embeddings with PGVector, buffer memory, and an Adzuna HTTP node. The Python service keeps that same tool and retrieval design while making it runnable locally with zero paid services. Document text is chunked at sentence boundaries with overlap so retrieved excerpts stay readable. Reported latency measures retrieval alone and excludes external API calls.
