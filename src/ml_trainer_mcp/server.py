"""ML Trainer MCP server entrypoint.

Exposes dataset loading, model training, evaluation and visualization as
MCP tools so that any MCP-compatible client (Claude Desktop, Claude Code,
the MCP Inspector, LangChain, etc.) can drive a complete ML workflow.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from ml_trainer_mcp.tools import evaluation, loader, training, visualization

mcp = FastMCP("ml-trainer-mcp")

loader.register(mcp)
training.register(mcp)
evaluation.register(mcp)
visualization.register(mcp)


def main() -> None:
    """Run the server over stdio. This is the console-script entry point."""
    mcp.run()


if __name__ == "__main__":
    main()