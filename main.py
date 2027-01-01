"""Command-line interface for the lead research agent.

Usage:
    python main.py research "Canva"
    python main.py ask "Canva" "Who is the CEO?"
    python main.py ask "Canva"              # interactive: ask many questions
"""
import argparse

from agent.graph import build_graph
from agent.qa import answer_question


def research(company: str) -> None:
    print(f"Researching {company}...")
    graph = build_graph()
    final_profile = None
    # stream_mode="updates" yields one item per finished node, so we can
    # show progress as the agent works through its steps.
    for update in graph.stream({"company": company}, stream_mode="updates"):
        for node_name, changes in update.items():
            print(f"[{node_name}] done")
            if "profile" in changes:
                final_profile = changes["profile"]

    print("\n" + "=" * 60)
    print(final_profile.model_dump_json(indent=2))


def ask(company: str, question: str) -> None:
    result = answer_question(company, question)
    print(f"\nAnswer:\n{result['answer']}\n")
    print("Retrieved from (smaller distance = closer in meaning):")
    for c in result["chunks"]:
        print(f"  {c['distance']:.3f}  {c['source']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lead research agent")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("research", help="Research a company and save its profile")
    r.add_argument("company", help="Company name, e.g. Canva")

    a = sub.add_parser("ask", help="Ask a follow-up question about a researched company")
    a.add_argument("company", help="Company name, as researched before")
    a.add_argument("question", nargs="?", help="Your question (omit for interactive mode)")

    args = parser.parse_args()
    if args.command == "research":
        research(args.company)
    elif args.question:
        ask(args.company, args.question)
    else:
        print(f"Ask about {args.company} (empty line to quit)")
        while question := input("\n> ").strip():
            ask(args.company, question)


if __name__ == "__main__":
    main()
