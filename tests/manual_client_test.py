"""Manual end-to-end smoke test: drives the server via the real MCP client,
calling tools in the same sequence a human (or LLM) would in a session.

Run with: uv run python tests/manual_client_test.py
"""

import asyncio
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PARAMS = StdioServerParameters(
    command="uv",
    args=["run", "ml-trainer-mcp"],
    cwd=str(Path(__file__).resolve().parent.parent),
)

CSV_PATH = str(Path(__file__).resolve().parent.parent / "sample_data" / "housing.csv")


def _print_result(label: str, result) -> None:
    text = "\n".join(block.text for block in result.content if hasattr(block, "text"))
    print(f"\n=== {label} ===\n{text}")


async def main() -> None:
    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:", [t.name for t in tools.tools])

            r = await session.call_tool("load_csv", {"path": CSV_PATH})
            _print_result("load_csv", r)

            r = await session.call_tool("dataset_info", {})
            _print_result("dataset_info", r)

            r = await session.call_tool("list_columns", {})
            _print_result("list_columns", r)

            r = await session.call_tool("missing_values", {})
            _print_result("missing_values", r)

            r = await session.call_tool(
                "train_random_forest",
                {"target": "price", "n_estimators": 50},
            )
            _print_result("train_random_forest", r)

            r = await session.call_tool("evaluate_model", {"test_size": 0.3})
            _print_result("evaluate_model", r)

            r = await session.call_tool("feature_importance", {})
            _print_result("feature_importance", r)

            r = await session.call_tool(
                "predict",
                {
                    "input_data": {
                        "sqft": 1700,
                        "bedrooms": 3,
                        "bathrooms": 2,
                        "age_years": 9,
                    }
                },
            )
            _print_result("predict", r)

            # Negative-path check: missing feature should raise a clear error.
            r = await session.call_tool(
                "predict", {"input_data": {"sqft": 1700}}
            )
            _print_result("predict (missing features, expect error)", r)


if __name__ == "__main__":
    asyncio.run(main())