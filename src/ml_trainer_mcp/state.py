"""Shared in-memory state for the ML Trainer MCP server.

A single global AppState instance holds the currently loaded dataset and the
currently trained model, so that tools (which are stateless functions) can
cooperate across calls within one session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

ModelKind = Literal["linear_regression", "random_forest"]


@dataclass
class TrainedModel:
    """Wraps a fitted estimator together with the metadata needed to use it."""

    kind: ModelKind
    estimator: Any
    target: str
    feature_columns: list[str]
    task_type: Literal["regression"] = "regression"


@dataclass
class AppState:
    """Holds everything that persists between tool calls in a session."""

    dataframe: pd.DataFrame | None = None
    source_path: str | None = None
    model: TrainedModel | None = None
    last_metrics: dict[str, float] = field(default_factory=dict)

    def require_dataframe(self) -> pd.DataFrame:
        if self.dataframe is None:
            raise ValueError(
                "No dataset is loaded. Call load_csv(path) first."
            )
        return self.dataframe

    def require_model(self) -> TrainedModel:
        if self.model is None:
            raise ValueError(
                "No model has been trained yet. Call train_linear_regression "
                "or train_random_forest first."
            )
        return self.model

    def set_dataframe(self, df: pd.DataFrame, path: str) -> None:
        self.dataframe = df
        self.source_path = path
        # A new dataset invalidates any previously trained model.
        self.model = None
        self.last_metrics = {}

    def set_model(self, model: TrainedModel) -> None:
        self.model = model
        self.last_metrics = {}


# Module-level singleton shared by every tool module.
state = AppState()