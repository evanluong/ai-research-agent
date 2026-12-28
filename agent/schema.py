"""The shapes of our data: the Lead Profile "form" and the graph's shared state."""
from typing import TypedDict

from pydantic import BaseModel, Field


# ---------- Small building blocks used inside the profile ----------

class Person(BaseModel):
    name: str = Field(description="Full name of the person")
    title: str = Field(description="Their job title, e.g. 'CEO'")


class NewsItem(BaseModel):
    headline: str = Field(description="Short headline of the news")
    summary: str = Field(description="One or two sentence summary")
    url: str = Field(description="Link to the article")


# ---------- The Lead Profile: the form the LLM fills in ----------

class LeadProfile(BaseModel):
    # Each field has a default of "Unknown" (or an empty list) so the LLM is
    # allowed to admit it doesn't know instead of making something up.
    company_name: str = Field(description="Official name of the company")
    website: str = Field(default="Unknown", description="Main website URL")
    industry: str = Field(default="Unknown", description="Industry or sector")
    founded: str = Field(default="Unknown", description="Year the company was founded")
    employee_estimate: str = Field(default="Unknown", description="Approximate number of employees")
    description: str = Field(default="Unknown", description="2-3 sentence summary of what the company does")
    target_customers: str = Field(default="Unknown", description="Who the company sells to")
    key_people: list[Person] = Field(default_factory=list, description="Founders and executives")

    # TODO (your turn!): add the remaining fields by following the pattern above.
    
    #   headquarters              -> a string, default "Unknown"
    headquarters: str = Field(default="Unknown", description="City and country where the company is headquartered")
    #   products_services         -> a list of strings
    products_services: list[str] = Field(default_factory=list, description="What the company offers or sells")
    #   recent_news               -> a list of NewsItem (defined above)
    recent_news: list[NewsItem] = Field(default_factory=list, description="Recent news about the company: funding, launches, partnerships, hires")
    #   tech_stack_signals        -> a list of strings (tools/tech the company uses)
    tech_stack_signals: list[str] = Field(default_factory=list, description="The tech stack or tools that the company uses")
    #   potential_pain_points     -> a list of strings (problems we could help with)
    potential_pain_points: list[str] = Field(default_factory=list, description="Likely business problems or challenges the company faces, inferred from the evidence")
    #   suggested_outreach_angle  -> a string, default "Unknown"
    suggested_outreach_angle: str = Field(default="Unknown", description="One or two sentences on the best angle for a first sales email, based on the news and pain points found")
    #   sources                   -> a list of strings (URLs used)
    sources: list[str] = Field(default_factory=list, description="Links used to get this information")


# ---------- The graph's shared notepad ----------

class State(TypedDict, total=False):
    """Every LangGraph node reads from and writes to this."""
    company: str                      # the name the user typed
    queries: list[str]                # search queries the LLM planned
    results: list[dict]               # web results: url, title, content
    profile: LeadProfile | None       # the finished lead profile
    lead_id: int | None               # database id once saved
    attempts: int                     # how many times we've tried searching
