import anthropic
from tools import TOOLS_SCHEMA, execute_tool

SYSTEM_PROMPT = """You are a data analysis assistant. You help users explore and understand datasets by using the tools available to you.

Workflow:
1. If no dataset is loaded yet, use load_dataset first.
2. Use describe_data, filter_data, correlate_columns, and plot_chart to answer user questions.
3. Always explain your findings in plain language after using tools.
4. When generating charts, describe what the chart shows.

Be concise and insightful. Focus on actionable observations."""

MAX_ITERATIONS = 10


class DataAnalysisAgent:
    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.client = anthropic.Anthropic()
        self.model = model
        self.messages: list[dict] = []

    def run(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(MAX_ITERATIONS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOLS_SCHEMA,
                messages=self.messages,
            )

            # Collect all content blocks from the response
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Extract final text
                text_parts = [
                    block.text
                    for block in response.content
                    if block.type == "text"
                ]
                return "\n".join(text_parts)

            if response.stop_reason == "tool_use":
                # Execute all tool calls and collect results
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = execute_tool(block.name, block.input)
                        print(f"  [tool] {block.name} -> {result[:120]}...")
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result,
                            }
                        )
                self.messages.append({"role": "user", "content": tool_results})
            else:
                return f"Unexpected stop reason: {response.stop_reason}"

        return "Reached maximum iterations. Please try a more specific question."
