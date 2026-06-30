"""Dataset loading and inspection tools."""

from __future__ import annotations

import pandas as pd
from mcp.server.fastmcp import FastMCP

from ml_trainer_mcp.state import state


def register(mcp: FastMCP) -> None:
    """Register dataset tools on the given FastMCP server instance."""

    @mcp.tool()
    def load_csv(path: str) -> str:
        """Load a CSV file from disk into memory as the active dataset.

        This replaces any previously loaded dataset and clears any
        previously trained model, since they were tied to the old data.

        Args:
            path: Filesystem path to a .csv file.
        """
        try:
            df = pd.read_csv(path)
        except FileNotFoundError as exc:
            raise ValueError(f"File not found: {path}") from exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"File is empty: {path}") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse '{path}' as CSV: {exc}") from exc

        if df.empty:
            raise ValueError(f"'{path}' loaded but contains zero rows.")

        state.set_dataframe(df, path)
        return (
            f"Loaded '{path}': {df.shape[0]} rows x {df.shape[1]} columns.\n"
            f"Columns: {', '.join(df.columns)}"
        )

    @mcp.tool()
    def dataset_info() -> str:
        """Return shape, dtypes, and basic summary stats for the active dataset."""
        df = state.require_dataframe()
        lines = [
            f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
            f"Source: {state.source_path}",
            "",
            "Dtypes:",
        ]
        for col, dtype in df.dtypes.items():
            lines.append(f"  {col}: {dtype}")

        numeric_df = df.select_dtypes(include="number")
        if not numeric_df.empty:
            lines.append("")
            lines.append("Numeric summary:")
            lines.append(numeric_df.describe().to_string())

        return "\n".join(lines)

    @mcp.tool()
    def list_columns() -> list[str]:
        """Return the list of column names in the active dataset."""
        df = state.require_dataframe()
        return list(df.columns)

    @mcp.tool()
    def missing_values() -> str:
        """Report the count and percentage of missing values per column."""
        df = state.require_dataframe()
        counts = df.isna().sum()
        counts = counts[counts > 0].sort_values(ascending=False)

        if counts.empty:
            return "No missing values in any column."

        pct = (counts / len(df) * 100).round(2)
        lines = ["Missing values found:"]
        for col in counts.index:
            lines.append(f"  {col}: {counts[col]} ({pct[col]}%)")
        return "\n".join(lines)