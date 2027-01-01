"""Follow-up questions: retrieve the closest saved chunks, then let the LLM answer."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agent.db import search_chunks
from agent.embeddings import embed

load_dotenv()

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)

ANSWER_PROMPT = """
You are answering questions about the company {company} for a salesperson.
Answer using ONLY the notes below. If the notes do not contain the answer,
say "I don't know based on the saved research." Do not use outside knowledge.
Mention the source (URL or section name) of the facts you use.

NOTES:
{notes}

QUESTION: {question}
"""


def answer_question(company: str, question: str, k: int = 5) -> dict:
    """Return the LLM's answer plus the chunks it was based on."""
    # 1. Embed the question with the SAME model used when saving.
    question_vector = embed([question])[0]

    # 2. Vector search: the k closest chunks for this company.
    chunks = search_chunks(company, question_vector, k)
    if not chunks:
        return {"answer": f"No saved research found for {company!r}. Run `research` first.",
                "chunks": []}

    # 3. Give those chunks to the LLM as its only source of truth.
    notes = "\n\n".join(f"[{c['source']}]\n{c['content']}" for c in chunks)
    reply = llm.invoke(ANSWER_PROMPT.format(company=company, notes=notes, question=question))
    return {"answer": reply.content, "chunks": chunks}
