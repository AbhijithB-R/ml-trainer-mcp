"""Unit tests for state management and tool logic edge cases.

These test the underlying functions directly (not over the MCP protocol)
for fast, isolated coverage of error paths. See manual_client_test.py for
a full protocol-level smoke test.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ml_trainer_mcp.state import AppState, TrainedModel
from ml_trainer_mcp.tools.training import _prepare_features


def test_require_dataframe_raises_when_empty():
    state = AppState()
    with pytest.raises(ValueError, match="No dataset is loaded"):
        state.require_dataframe()


def test_require_model_raises_when_untrained():
    state = AppState()
    with pytest.raises(ValueError, match="No model has been trained"):
        state.require_model()


def test_set_dataframe_clears_previous_model():
    state = AppState()
    state.model = TrainedModel(
        kind="linear_regression",
        estimator=object(),
        target="y",
        feature_columns=["x"],
    )
    state.set_dataframe(pd.DataFrame({"x": [1, 2], "y": [3, 4]}), "fake.csv")
    assert state.model is None


def test_prepare_features_missing_target_raises():
    df = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(ValueError, match="not found"):
        _prepare_features(df, "missing_col")


def test_prepare_features_no_numeric_columns_raises():
    df = pd.DataFrame({"target": [1, 2, 3], "category": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="No numeric feature columns"):
        _prepare_features(df, "target")


def test_prepare_features_drops_missing_rows():
    df = pd.DataFrame(
        {
            "feat": [1.0, 2.0, None, 4.0],
            "target": [10.0, None, 30.0, 40.0],
        }
    )
    X, y, cols = _prepare_features(df, "target")
    # Only rows 0 and 3 have both feat and target present.
    assert len(X) == 2
    assert cols == ["feat"]


def test_prepare_features_all_missing_raises():
    # float("nan") keeps the column numeric-dtype (unlike None, which pandas
    # infers as object-dtype), so this exercises the dropna-emptied-everything
    # path rather than being filtered out earlier by the numeric-dtype check.
    df = pd.DataFrame({"feat": [float("nan"), float("nan")], "target": [1.0, 2.0]})
    with pytest.raises(ValueError, match="No complete rows"):
        _prepare_features(df, "target")