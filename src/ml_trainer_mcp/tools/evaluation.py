"""Model evaluation, prediction, and explainability tools."""

from __future__ import annotations

import pandas as pd
from mcp.server.fastmcp import FastMCP
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from ml_trainer_mcp.state import state


def register(mcp: FastMCP) -> None:
    """Register evaluation tools on the given FastMCP server instance."""

    @mcp.tool()
    def evaluate_model(test_size: float = 0.2, random_state: int = 42) -> str:
        """Evaluate the currently trained model on a held-out test split.

        Re-splits the active dataset into train/test, refits a fresh copy of
        the trained model's configuration on the train portion, and reports
        metrics on the test portion. This gives an honest estimate of
        generalization performance rather than reusing the training fit.

        Args:
            test_size: Fraction of rows to hold out for testing (0 to 1).
            random_state: Seed for the train/test split.
        """
        df = state.require_dataframe()
        trained = state.require_model()

        from sklearn.base import clone

        feature_df = df[trained.feature_columns]
        combined = pd.concat([feature_df, df[trained.target]], axis=1).dropna()
        X = combined[trained.feature_columns]
        y = combined[trained.target]

        if len(X) < 5:
            raise ValueError(
                "Not enough complete rows to evaluate with a train/test split."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        eval_estimator = clone(trained.estimator)
        eval_estimator.fit(X_train, y_train)
        preds = eval_estimator.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, preds)

        state.last_metrics = {"mae": mae, "rmse": rmse, "r2": r2}

        return (
            f"Evaluation of {trained.kind} on target '{trained.target}' "
            f"({len(X_test)} test rows, {int(test_size * 100)}% holdout):\n"
            f"  MAE:  {mae:.4f}\n"
            f"  RMSE: {rmse:.4f}\n"
            f"  R^2:  {r2:.4f}\n\n"
            f"Note: this fits a fresh copy of the model on the train split "
            f"to evaluate it; the model in memory (used by predict()) is "
            f"still the one fit on the full dataset by the train_* tool."
        )

    @mcp.tool()
    def predict(input_data: dict[str, float]) -> str:
        """Predict the target value for a single new row of feature values.

        Args:
            input_data: Mapping of feature column name to value. Must
                include every feature column the model was trained on.
        """
        trained = state.require_model()

        missing = [c for c in trained.feature_columns if c not in input_data]
        if missing:
            raise ValueError(
                f"Missing required feature(s): {', '.join(missing)}. "
                f"Expected: {', '.join(trained.feature_columns)}"
            )

        extra = [c for c in input_data if c not in trained.feature_columns]
        row = {col: input_data[col] for col in trained.feature_columns}
        X = pd.DataFrame([row])

        prediction = trained.estimator.predict(X)[0]

        note = f" (ignored unused key(s): {', '.join(extra)})" if extra else ""
        return f"Predicted {trained.target}: {prediction:.4f}{note}"

    @mcp.tool()
    def feature_importance() -> str:
        """Report feature importance or coefficients for the trained model.

        Random forests report Gini-based feature importances. Linear
        regression reports coefficients (sign and magnitude indicate
        direction and relative influence, given the original feature scale).
        """
        trained = state.require_model()

        if trained.kind == "random_forest":
            importances = trained.estimator.feature_importances_
            label = "Feature importances (Random Forest)"
        elif trained.kind == "linear_regression":
            importances = trained.estimator.coef_
            label = "Coefficients (Linear Regression)"
        else:
            raise ValueError(f"Unsupported model kind: {trained.kind}")

        pairs = sorted(
            zip(trained.feature_columns, importances),
            key=lambda p: abs(p[1]),
            reverse=True,
        )
        lines = [label + ":"]
        for name, value in pairs:
            lines.append(f"  {name}: {value:.4f}")
        return "\n".join(lines)