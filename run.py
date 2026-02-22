#!/usr/bin/env python3
"""Interactive CLI for the Data Analysis Agent."""

import sys
from agent import DataAnalysisAgent
from tools import execute_tool


def main():
    print("=" * 60)
    print("  Data Analysis Agent")
    print("  Type your questions. Type 'quit' to exit.")
    print("=" * 60)

    agent = DataAnalysisAgent()

    # Auto-load dataset if passed as CLI argument
    if len(sys.argv) > 1:
        filename = sys.argv[1]
        print(f"\nLoading dataset: {filename}")
        result = execute_tool("load_dataset", {"filename": filename})
        print(result)
        # Prime the agent's conversation with the load context
        agent.messages.append(
            {"role": "user", "content": f"I've loaded the dataset '{filename}'. Here's the info:\n{result}"}
        )
        agent.messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": f"Dataset '{filename}' is loaded and ready. What would you like to know about it?"}]}
        )
        print(f"\nDataset '{filename}' is loaded and ready.\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print()
        response = agent.run(user_input)
        print(f"Agent > {response}\n")


if __name__ == "__main__":
    main()
