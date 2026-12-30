"""Command-line interface for the lead research agent.

Usage:
    python main.py research "Canva"
"""
import argparse

from agent.graph import build_graph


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Lead research agent")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("research", help="Research a company and save its profile")
    r.add_argument("company", help="Company name, e.g. Canva")

    args = parser.parse_args()
    if args.command == "research":
        research(args.company)


if __name__ == "__main__":
    main()
