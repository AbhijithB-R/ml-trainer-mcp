"""Tests for visualization tools — verify PNGs are generated without errors."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from ml_trainer_mcp.state import AppState, TrainedModel
from ml_trainer_mcp.tools.training import _prepare_features

# ------------------------------------------------------------------ #
#  Fixtures                                                            #
# ------------------------------------------------------------------ #

SAMPLE_CSV = Path(__file__).parent.parent / "sample_data" / "housing.csv"


@pytest.fixture()
def housing_df():
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture()
def trained_rf_state(housing_df, tmp_path, monkeypatch):
    """AppState with a trained RandomForest, output dir patched to tmp_path."""
    import ml_trainer_mcp.tools.visualization as viz

    monkeypatch.setattr(viz, "_output_dir", lambda: tmp_path)

    s = AppState()
    s.set_dataframe(housing_df, str(SAMPLE_CSV))
    X, y, feat_cols = _prepare_features(housing_df, "price")
    est = RandomForestRegressor(n_estimators=10, random_state=42)
    est.fit(X, y)
    s.set_model(TrainedModel(kind="random_forest", estimator=est,
                             target="price", feature_columns=feat_cols))

    # Patch the module-level singleton
    monkeypatch.setattr("ml_trainer_mcp.tools.visualization.state", s)
    monkeypatch.setattr("ml_trainer_mcp.state.state", s)
    return s, tmp_path


@pytest.fixture()
def trained_lr_state(housing_df, tmp_path, monkeypatch):
    """AppState with a trained LinearRegression, output dir patched to tmp_path."""
    import ml_trainer_mcp.tools.visualization as viz

    monkeypatch.setattr(viz, "_output_dir", lambda: tmp_path)

    s = AppState()
    s.set_dataframe(housing_df, str(SAMPLE_CSV))
    X, y, feat_cols = _prepare_features(housing_df, "price")
    est = LinearRegression()
    est.fit(X, y)
    s.set_model(TrainedModel(kind="linear_regression", estimator=est,
                             target="price", feature_columns=feat_cols))

    monkeypatch.setattr("ml_trainer_mcp.tools.visualization.state", s)
    monkeypatch.setattr("ml_trainer_mcp.state.state", s)
    return s, tmp_path


# ------------------------------------------------------------------ #
#  Tests                                                               #
# ------------------------------------------------------------------ #

def test_plot_dataset_overview_creates_file(trained_rf_state, monkeypatch):
    from mcp.server.fastmcp import FastMCP
    from ml_trainer_mcp.tools import visualization

    _, tmp_path = trained_rf_state
    mcp = FastMCP("test")
    visualization.register(mcp)
    fn = {t.name: t.fn for t in mcp._tool_manager.list_tools()}

    out = fn["plot_dataset_overview"]("overview_test.png")
    assert Path(out).exists(), f"Expected file at {out}"
    assert out.endswith(".png")


def test_plot_model_performance_rf(trained_rf_state):
    from mcp.server.fastmcp import FastMCP
    from ml_trainer_mcp.tools import visualization

    _, tmp_path = trained_rf_state
    mcp = FastMCP("test")
    visualization.register(mcp)
    fn = {t.name: t.fn for t in mcp._tool_manager.list_tools()}

    out = fn["plot_model_performance"](output_filename="perf_rf_test.png")
    assert Path(out).exists()


def test_plot_model_performance_lr(trained_lr_state):
    from mcp.server.fastmcp import FastMCP
    from ml_trainer_mcp.tools import visualization

    _, tmp_path = trained_lr_state
    mcp = FastMCP("test")
    visualization.register(mcp)
    fn = {t.name: t.fn for t in mcp._tool_manager.list_tools()}

    out = fn["plot_model_performance"](output_filename="perf_lr_test.png")
    assert Path(out).exists()


def test_plot_learning_curve_creates_file(trained_rf_state):
    from mcp.server.fastmcp import FastMCP
    from ml_trainer_mcp.tools import visualization

    _, tmp_path = trained_rf_state
    mcp = FastMCP("test")
    visualization.register(mcp)
    fn = {t.name: t.fn for t in mcp._tool_manager.list_tools()}

    out = fn["plot_learning_curve"](output_filename="lc_test.png")
    assert Path(out).exists()


def test_plot_dataset_overview_requires_loaded_data(monkeypatch):
    """Calling a viz tool before load_csv should raise ValueError."""
    from mcp.server.fastmcp import FastMCP
    from ml_trainer_mcp.state import AppState
    from ml_trainer_mcp.tools import visualization

    empty = AppState()
    monkeypatch.setattr("ml_trainer_mcp.tools.visualization.state", empty)

    mcp = FastMCP("test")
    visualization.register(mcp)
    fn = {t.name: t.fn for t in mcp._tool_manager.list_tools()}

    with pytest.raises(ValueError, match="No dataset is loaded"):
        fn["plot_dataset_overview"]()


def test_plot_model_performance_requires_trained_model(trained_rf_state, monkeypatch):
    """Calling plot_model_performance before training should raise ValueError."""
    from mcp.server.fastmcp import FastMCP
    from ml_trainer_mcp.state import AppState
    from ml_trainer_mcp.tools import visualization

    s, _ = trained_rf_state
    no_model = AppState()
    no_model.set_dataframe(s.dataframe, "fake.csv")
    monkeypatch.setattr("ml_trainer_mcp.tools.visualization.state", no_model)

    mcp = FastMCP("test")
    visualization.register(mcp)
    fn = {t.name: t.fn for t in mcp._tool_manager.list_tools()}

    with pytest.raises(ValueError, match="No model has been trained"):
        fn["plot_model_performance"]()