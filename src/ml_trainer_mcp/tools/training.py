"""Model training tools."""

from __future__ import annotations

import pandas as pd
from mcp.server.fastmcp import FastMCP
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from ml_trainer_mcp.state import TrainedModel, state


def _prepare_features(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Validate the target column and split out numeric feature columns.

    Only numeric, non-target columns are used as features. Rows with missing
    values in the features or target are dropped, mirroring a minimal,
    predictable preprocessing step appropriate for a first training pass.
    """
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. Available columns: "
            f"{', '.join(df.columns)}"
        )

    feature_df = df.drop(columns=[target]).select_dtypes(include="number")
    if feature_df.empty:
        raise ValueError(
            "No numeric feature columns available after excluding the "
            "target. Categorical encoding isn't implemented yet."
        )

    combined = pd.concat([feature_df, df[target]], axis=1).dropna()
    if combined.empty:
        raise ValueError(
            "No complete rows remain after dropping missing values in the "
            "features or target."
        )

    X = combined[feature_df.columns]
    y = combined[target]
    return X, y, list(feature_df.columns)


def register(mcp: FastMCP) -> None:
    """Register training tools on the given FastMCP server instance."""

    @mcp.tool()
    def train_linear_regression(target: str) -> str:
        """Train a linear regression model to predict the target column.

        Uses all numeric columns (other than the target) as features.
        Rows with missing values are dropped before fitting.

        Args:
            target: Name of the column to predict.
        """
        df = state.require_dataframe()
        X, y, feature_columns = _prepare_features(df, target)

        model = LinearRegression()
        model.fit(X, y)

        state.set_model(
            TrainedModel(
                kind="linear_regression",
                estimator=model,
                target=target,
                feature_columns=feature_columns,
            )
        )

        return (
            f"Trained LinearRegression on target '{target}' using "
            f"{len(feature_columns)} feature(s): {', '.join(feature_columns)}.\n"
            f"Trained on {len(X)} rows. R^2 on training data: "
            f"{model.score(X, y):.4f}"
        )

    @mcp.tool()
    def train_random_forest(
        target: str,
        n_estimators: int = 100,
        max_depth: int | None = None,
        random_state: int = 42,
    ) -> str:
        """Train a random forest regressor to predict the target column.

        Uses all numeric columns (other than the target) as features.
        Rows with missing values are dropped before fitting.

        Args:
            target: Name of the column to predict.
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of each tree (None = unlimited).
            random_state: Seed for reproducibility.
        """
        df = state.require_dataframe()
        X, y, feature_columns = _prepare_features(df, target)

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        model.fit(X, y)

        state.set_model(
            TrainedModel(
                kind="random_forest",
                estimator=model,
                target=target,
                feature_columns=feature_columns,
            )
        )

        return (
            f"Trained RandomForestRegressor (n_estimators={n_estimators}, "
            f"max_depth={max_depth}) on target '{target}' using "
            f"{len(feature_columns)} feature(s): {', '.join(feature_columns)}.\n"
            f"Trained on {len(X)} rows. R^2 on training data: "
            f"{model.score(X, y):.4f}"
        )