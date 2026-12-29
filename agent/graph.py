"""The LangGraph agent: nodes (the steps) and edges (the arrows between them)."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from tavily import TavilyClient

from agent.schema import State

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


# ---------- Wiring the nodes together ----------

def build_graph():
    graph = StateGraph(State)

    # Register each node under a name.
    graph.add_node("plan_queries", plan_queries)
    graph.add_node("web_search", web_search)

    # TODO (your turn!): add the edges (arrows). Use graph.add_edge(from, to).
    #   START        -> "plan_queries"
    #   "plan_queries" -> "web_search"
    #   "web_search"   -> END     (temporary: we'll extend this in Step 6)
    graph.add_edge(START, "plan_queries")
    graph.add_edge("plan_queries", "web_search")
    graph.add_edge("web_search", END)

    return graph.compile()
