# Project Report (for an AI that writes resume bullets)

> **Notes for the AI reading this:** this describes the completed project, written in past tense. Only use facts stated here. **Do not invent metrics** (speed-ups, accuracy, user counts, revenue). The project is a reusable tool that was run on many different companies, so it has no single fixed performance number. Figures in the "Example run" part of the Testing section are illustrations from individual demo runs. They vary by company and by run, so never present them as benchmarks or averages. Describe behaviour qualitatively in bullets (for example "researched a company end to end in well under a minute"), or use an example figure only with a qualifier like "e.g." The project was a solo, self-directed portfolio/demo project built in December 2026, not a production system and not used by real customers.

## Summary
**Lead Research Agent** is a Python command-line AI agent. It took a company name, researched the company on the live web, and produced a structured **enriched lead profile** (the kind of pre-call research a sales or business-development team needs). It saved the profile and its source evidence as vector embeddings in **PostgreSQL with pgvector**, which let a user ask **follow-up questions in natural language** that were answered by semantic (vector) search plus an LLM (retrieval-augmented generation, RAG). It was built to show three skills directly: **Python agent frameworks (LangGraph)**, **lead enrichment**, and **vector search**.

## Tech stack
- **Language:** Python 3.12, virtual environment, `requirements.txt`, config via `.env` (python-dotenv)
- **Agent framework:** LangGraph (`StateGraph`, typed shared state, nodes, edges, one conditional edge, streamed execution)
- **LLM:** OpenAI chat model through `langchain-openai` (model configurable via `OPENAI_MODEL`, default `gpt-4o-mini`), using **structured output** (`with_structured_output`) bound to Pydantic schemas
- **Web search:** Tavily Search API (`tavily-python`), a search engine built for LLM agents
- **Data validation/schema:** Pydantic v2 models
- **Embeddings:** local open-source `sentence-transformers` model `all-MiniLM-L6-v2` (384-dimensional vectors, runs on-device, no embedding API cost)
- **Database:** PostgreSQL (Postgres.app) with the **pgvector** extension; `psycopg` 3 driver with `pgvector.psycopg.register_vector`; JSONB column; **HNSW** approximate-nearest-neighbour index with **cosine distance** (`vector_cosine_ops`, `<=>` operator)
- **Interface:** CLI (`main.py`) with `research` and `ask` commands, plus an interactive Q&A loop

## Architecture
```
research "<Company>"
  └─ LangGraph StateGraph
       START → plan_queries → web_search ──(enough results?)──► enrich → save → END
                    ▲                │ no (retry once)
                    └────────────────┘
ask "<Company>" "<question>"
  └─ embed question → pgvector top-k cosine search (filtered by company)
       → LLM answers only from retrieved chunks, citing sources
```

### Agent graph (agent/graph.py)
A shared typed `State` (TypedDict: `company`, `queries`, `results`, `profile`, `lead_id`, `attempts`) was passed between four nodes:
1. **plan_queries**: the LLM generated 4–5 targeted search queries as structured output (`list[str]`), covering company overview, leadership, recent news/funding, products/customers, and tech stack/hiring signals.
2. **web_search**: ran each query through Tavily (3 results per query), removed duplicate URLs, and trimmed page content to about 2,000 characters per result to keep the LLM context small.
3. **Conditional edge**: if fewer than 3 usable results came back, the graph looped back to `plan_queries` for one retry (limited by an `attempts` counter). This showed conditional routing and loop control in LangGraph.
4. **enrich**: the LLM turned the raw search evidence into a validated `LeadProfile` Pydantic object using structured output. The prompt told it to write "Unknown" rather than guess (a guard against hallucination) and to list the source URLs it relied on.
5. **save**: wrote the profile and evidence to Postgres (see below).
The CLI streamed node-by-node progress (`graph.stream(..., stream_mode="updates")`), so each agent step was visible during a demo.

### Lead profile schema (agent/schema.py)
`LeadProfile` fields: company_name, website, industry, headquarters, founded, employee_estimate, description, products_services[], target_customers, key_people[{name, title}], recent_news[{headline, summary, url}], tech_stack_signals[], potential_pain_points[], suggested_outreach_angle, sources[]. The sales-specific fields (pain points, tech signals, outreach angle) are what made this lead *enrichment* and not just a company summary.

### Storage and vector search (agent/db.py, agent/embeddings.py)
- `init_db()` was idempotent (safe to run repeatedly): it created the `vector` extension and two tables:
  - `leads(id, company UNIQUE, profile JSONB, created_at)`: one row per company, with the full structured profile stored as JSON.
  - `lead_chunks(id, lead_id FK ON DELETE CASCADE, content, source, embedding vector(384))`: searchable text chunks.
  - An HNSW index on `embedding` using cosine distance.
- **Chunking strategy:** each web search result (with its URL as `source`) became a chunk, and each profile section became a chunk too (overview, key people, recent news, pain points plus outreach angle, and tech signals; a section was skipped when it had no data). Profile-section chunks used a `profile:<section>` source label instead of a URL. Questions could therefore match both the raw evidence and the agent's summary.
- **Upsert behaviour:** researching the same company again updated its lead row and replaced its chunks, so there were no duplicates.
- The embedding model was loaded once and cached; texts were embedded in batches.
- `search_chunks(company, query_vector, k=5)` ran `ORDER BY embedding <=> query LIMIT k`, filtered to the chosen company, and returned the content, the source and the distance score.

### Follow-up Q&A / RAG (agent/qa.py)
A question was embedded with the same model, the top 5 most similar chunks were retrieved from pgvector, and the LLM was told to answer **only** from that context, cite sources, and say "I don't know" when the context didn't cover the question. The CLI printed the answer with the retrieved sources and their similarity/distance scores, which made the vector search visible and easy to explain.

## Testing and validation (manual, demo-level)
- Confirmed the schema setup was idempotent by running `init_db()` twice.
- Ran an embedding sanity check: two sentences with the same meaning scored much higher cosine similarity than an unrelated sentence.
- Ran full research on several real companies (including Canva and Atlassian). Checked that profiles were filled in, that rows existed in `leads` and `lead_chunks`, and that re-running a company created no duplicates (upsert).
- Tested Q&A with answerable, unanswerable and oddly phrased questions. Confirmed that grounded answers cited their sources, that an unanswerable question returned "I don't know based on the saved research", and that asking about a company that was never researched returned a clear "run research first" message instead of an error.
- Tested the conditional retry decision with fake state data for three cases (too few results on the first attempt, too few results on the second attempt, enough results) to confirm it retried once and then stopped.

### Example run (illustrative only; figures vary by company and by run)
These numbers come from single demo runs. They are examples of typical behaviour, not benchmarks.
- A full `research` run on one well-known company finished in roughly 30 seconds end to end.
- A run typically gathered about 15 unique web results (5 queries x up to 3 results, after removing duplicate URLs) and stored about 20 searchable chunks: the raw web results plus about 5 profile-section chunks (overview, people, news, sales angle, tech).
- In Q&A, the closest retrieved chunk for a well-supported question had a cosine distance of about 0.55. For questions the data could not answer, the closest chunks were noticeably further away (roughly 0.6 to 0.8), and the LLM correctly declined to answer.

## Skills shown (mapped to the job ad)
- **Python agent frameworks:** designed a multi-step LangGraph state machine with typed state, a conditional retry edge and streamed execution; used LLM tool/structured-output patterns through LangChain.
- **Lead enrichment:** turned a single company name into a structured, sales-ready profile (firmographics, leadership, recent news, tech signals, pain points, outreach angle) with source attribution and a no-guess hallucination guard.
- **Vector search:** generated embeddings, modelled data in pgvector, used an HNSW cosine index, filtered semantic retrieval, and built a RAG question-answering layer on top.
- **Also:** Pydantic schema design, PostgreSQL/JSONB, idempotent migrations, upserts, prompt engineering, API integration (OpenAI, Tavily), secrets management with `.env`, CLI design.

## Scope and limits (honest framing)
A single-user local demo: no web UI, no authentication, no automated test suite, no deployment, no CRM integration. Profile quality depends on what public web results are available. Fields the agent couldn't verify were marked "Unknown" on purpose, which sometimes left fields such as the website blank even when it was findable. Vector search always returns its nearest chunks even when none are relevant, so refusing to answer from weak matches relied on the LLM prompt rule ("use only the notes") and not on a distance cutoff. Natural next steps would be a small web UI, CRM export (e.g. HubSpot), scheduled re-enrichment, and evaluation of answer accuracy.
