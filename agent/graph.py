"""The LangGraph agent: nodes (the steps) and edges (the arrows between them)."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from tavily import TavilyClient

from agent.db import init_db, save_lead
from agent.embeddings import embed
from agent.schema import LeadProfile, State

load_dotenv()

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

RESULTS_PER_QUERY = 3     # how many web results to keep per search
MAX_CHARS_PER_RESULT = 2000  # trim long pages so the LLM isn't overloaded


# ---------- Node 1: plan_queries ----------

class SearchPlan(BaseModel):
    """The 'form' the LLM fills in: just a list of search queries."""
    queries: list[str] = Field(description="4 to 5 web search queries")


# The prompt has three parts: a ROLE, the TASK, and what the OUTPUT should be.
# (The topic list is from your own draft.)
PLAN_PROMPT = """
You are a sales research assistant preparing for a first call with {company}.
Write 5 specific web search queries that together would uncover:
1. An overview of what {company} is and does.
2. Who leads {company}: the founders and executives.
3. Recent news about {company}: funding, launches, partnerships.
4. What {company} sells, and who its customers are.
5. What technology {company} uses, and any current hiring signals.

Include the company name in every query. Write each query as a short search
phrase, not a full sentence. Return one query per topic.
"""


def plan_queries(state: State) -> dict:
    """Ask the LLM what to search for."""
    planner = llm.with_structured_output(SearchPlan)  # forces the form shape
    plan = planner.invoke(PLAN_PROMPT.format(company=state["company"]))
    print(f"  planned {len(plan.queries)} queries")
    # Return ONLY what we're updating; LangGraph merges it into the State.
    return {"queries": plan.queries, "attempts": state.get("attempts", 0) + 1}


# ---------- Node 2: web_search ----------

def web_search(state: State) -> dict:
    """Run every planned query through Tavily and collect the results."""
    seen_urls: set[str] = set()
    results: list[dict] = []
    for query in state["queries"]:
        response = tavily.search(query, max_results=RESULTS_PER_QUERY)
        for item in response["results"]:
            if item["url"] in seen_urls:  # skip pages we already have
                continue
            seen_urls.add(item["url"])
            results.append(
                {
                    "url": item["url"],
                    "title": item["title"],
                    "content": item["content"][:MAX_CHARS_PER_RESULT],
                }
            )
    print(f"  collected {len(results)} unique web results")
    return {"results": results}


# ---------- Node 3: enrich ----------

ENRICH_PROMPT = """
You are a sales research analyst. Below are web search results about {company}.
Fill in the lead profile using ONLY information found in these results.

Rules:
- If a fact is not in the results, write "Unknown" (or leave the list empty).
  Never guess or use outside knowledge.
- For potential_pain_points and suggested_outreach_angle you may reason from
  the evidence (e.g. rapid hiring suggests scaling challenges), but stay grounded.
- In "sources", list the URLs you actually used.

WEB RESULTS:
{evidence}
"""


def enrich(state: State) -> dict:
    """The LLM turns messy web text into a structured LeadProfile."""
    if not state["results"]:
        raise RuntimeError(f"No web results found for {state['company']!r}.")
    evidence = "\n\n".join(
        f"[{r['url']}]\n{r['title']}\n{r['content']}" for r in state["results"]
    )
    extractor = llm.with_structured_output(LeadProfile)
    profile = extractor.invoke(
        ENRICH_PROMPT.format(company=state["company"], evidence=evidence)
    )
    print(f"  built profile for {profile.company_name}")
    return {"profile": profile}


# ---------- Node 4: save ----------

def build_chunks(state: State) -> list[tuple[str, str]]:
    """Make (text, source) pieces to embed: raw evidence + profile sections."""
    p: LeadProfile = state["profile"]
    chunks = [(f"{r['title']}\n{r['content']}", r["url"]) for r in state["results"]]

    # Profile sections: the agent's own summary, searchable too.
    chunks.append((
        f"{p.company_name} overview: {p.description} Industry: {p.industry}. "
        f"Headquarters: {p.headquarters}. Founded: {p.founded}. "
        f"Employees: {p.employee_estimate}. Customers: {p.target_customers}. "
        f"Products: {', '.join(p.products_services)}.",
        "profile:overview",
    ))
    if p.key_people:
        people = "; ".join(f"{x.name} ({x.title})" for x in p.key_people)
        chunks.append((f"Key people at {p.company_name}: {people}", "profile:people"))
    if p.recent_news:
        news = " ".join(f"{n.headline}: {n.summary}" for n in p.recent_news)
        chunks.append((f"Recent news about {p.company_name}: {news}", "profile:news"))
    if p.potential_pain_points or p.suggested_outreach_angle != "Unknown":
        chunks.append((
            f"Pain points of {p.company_name}: {'; '.join(p.potential_pain_points)}. "
            f"Outreach angle: {p.suggested_outreach_angle}",
            "profile:sales",
        ))
    if p.tech_stack_signals:
        chunks.append((
            f"Tech used by {p.company_name}: {', '.join(p.tech_stack_signals)}",
            "profile:tech",
        ))
    return chunks


def save(state: State) -> dict:
    """Embed the chunks and store the lead in Postgres."""
    init_db()
    chunks = build_chunks(state)
    vectors = embed([text for text, _ in chunks])  # one batch call
    rows = [(text, source, vec) for (text, source), vec in zip(chunks, vectors)]
    lead_id = save_lead(
        state["company"], state["profile"].model_dump(), rows
    )
    print(f"  saved lead #{lead_id} with {len(rows)} searchable chunks")
    return {"lead_id": lead_id}


# ---------- The decision: retry the search or move on? ----------

def after_search(state: State) -> str:
    """Return the NAME of the next node: "plan_queries" or "enrich"."""
    # TODO (your turn!): make this a real decision.
    #   - If we have fewer than 3 web results AND we've tried fewer than 2
    #     times (state["attempts"]), go back and plan again: "plan_queries"
    #   - Otherwise move on: "enrich"
    # For now it always moves on, so the graph still runs.
    if len(state["results"]) < 3 and state["attempts"] < 2:
        return "plan_queries"
    else:
        return "enrich"

# ---------- Wiring the nodes together ----------

def build_graph():
    graph = StateGraph(State)

    # Register each node under a name.
    graph.add_node("plan_queries", plan_queries)
    graph.add_node("web_search", web_search)
    graph.add_node("enrich", enrich)
    graph.add_node("save", save)

    # TODO (your turn!): add the edges (arrows). Use graph.add_edge(from, to).
    #   START        -> "plan_queries"
    #   "plan_queries" -> "web_search"
    #   "web_search"   -> END     (temporary: we'll extend this in Step 6)
    graph.add_edge(START, "plan_queries")
    graph.add_edge("plan_queries", "web_search")
    # A CONDITIONAL edge: after web_search, after_search() picks the next node.
    graph.add_conditional_edges("web_search", after_search, ["plan_queries", "enrich"])
    graph.add_edge("enrich", "save")
    graph.add_edge("save", END)

    return graph.compile()
