# Lead Research Agent

A small Python agent that takes a **company name**, researches it on the web, and saves an **enriched lead profile** to **PostgreSQL + pgvector**. You can then ask follow-up questions that are answered by **vector search** over what was saved.

Built with **LangGraph** (agent framework), **OpenAI** (LLM), **Tavily** (web search) and local **sentence-transformers** embeddings. It is a single-user demo project, not a production system.

## How it works

```mermaid
flowchart LR
    A[research 'Company'] --> B[plan_queries<br/>LLM writes 5 search queries]
    B --> C[web_search<br/>Tavily, dedupe URLs]
    C -->|fewer than 3 results,<br/>first attempt| B
    C -->|enough results| D[enrich<br/>LLM fills LeadProfile]
    D --> E[save<br/>embed chunks, store in pgvector]
    F[ask 'Company' 'question'] --> G[embed question]
    G --> H[pgvector top-5<br/>cosine search]
    H --> I[LLM answers from<br/>retrieved chunks only]
```

**Research** runs a LangGraph `StateGraph` with four nodes that share a typed state. A conditional edge retries the search once if too few results come back.

**Ask** is retrieval-augmented generation (RAG): the question is embedded, the 5 closest saved chunks are fetched from pgvector, and the LLM must answer from those chunks alone, or say it doesn't know.

## Design choices

- **Structured output:** the LLM fills in a Pydantic `LeadProfile` instead of writing free text, so the result is validated and consistent.
- **"Unknown" over guessing:** fields default to `"Unknown"` and the prompt forbids outside knowledge, to limit hallucination.
- **Two tables:** `leads` (one row per company, profile as JSONB) and `lead_chunks` (many searchable text pieces per company, each with a 384-dimension embedding).
- **Chunks come from two places:** the raw web results (evidence) and sections of the generated profile (summary), so questions can match either.
- **HNSW index with cosine distance** for fast similarity search.
- **Local embeddings** (`all-MiniLM-L6-v2`): free, no API key, and the same model is used when saving and when asking.
- **Upsert:** researching a company twice updates it instead of duplicating it.

## Project layout

```
main.py                 CLI: research / ask
agent/schema.py         LeadProfile (Pydantic) and the graph State
agent/graph.py          LangGraph nodes, edges and the retry decision
agent/db.py             tables, save_lead, search_chunks
agent/embeddings.py     text -> 384-number vectors
agent/qa.py             RAG question answering
PROJECT_REPORT.md       detailed write-up of the project
```

## Setup

You need Python 3.12, PostgreSQL with the pgvector extension (Postgres.app includes it), an [OpenAI API key](https://platform.openai.com/api-keys) and a [Tavily API key](https://app.tavily.com) (free tier).

1. **Create the database** (Postgres.app must be running):
   ```
   createdb leads
   ```
   On a Mac with Postgres.app, the command lives at
   `/Applications/Postgres.app/Contents/Versions/latest/bin/createdb`.
2. **Create a virtual environment and install dependencies:**
   ```
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Add your keys:**
   ```
   cp .env.example .env
   ```
   Then fill in `OPENAI_API_KEY` and `TAVILY_API_KEY` in `.env`.

The tables are created automatically the first time you run `research`. The first run also downloads the embedding model (about 90 MB).

## Usage

Research a company (takes about 30 seconds):
```
python main.py research "Canva"
```

Ask a follow-up question:
```
python main.py ask "Canva" "Who leads the company?"
```

Or start an interactive session (press Enter on an empty line to quit):
```
python main.py ask "Canva"
```

Each answer is printed with the chunks it was based on and their distance (smaller means closer in meaning).

## Limitations

- Command line only, with no web UI, no authentication and no automated tests.
- Profile quality depends on what the public web search returns. Unverified fields are left as "Unknown" on purpose.
- Vector search always returns its nearest chunks, even when none are relevant. Only the prompt stops the LLM from answering from weak matches.
