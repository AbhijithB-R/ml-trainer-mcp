"""Visualization tools — generate plots as PNG files for the active dataset/model.

Each tool writes a .png to an output directory and returns the file path so
the MCP client can display or forward it to the user.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for server use

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from mcp.server.fastmcp import FastMCP
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from ml_trainer_mcp.state import state

# Consistent visual identity across all plots
PALETTE = {
    "bg":       "#0D1117",   # near-black canvas
    "panel":    "#161B22",   # card background
    "border":   "#30363D",   # subtle grid / axes
    "accent":   "#58A6FF",   # primary data colour (GitHub-blue)
    "accent2":  "#3FB950",   # secondary / positive (GitHub-green)
    "accent3":  "#F78166",   # tertiary / negative (GitHub-red)
    "text":     "#C9D1D9",   # body text
    "subtext":  "#8B949E",   # secondary labels
}

def _apply_theme(fig: plt.Figure, axes) -> None:
    """Apply the dark theme to fig + all axes in-place."""
    fig.patch.set_facecolor(PALETTE["bg"])
    ax_list = axes if hasattr(axes, "__iter__") else [axes]
    for ax in ax_list:
        ax.set_facecolor(PALETTE["panel"])
        ax.tick_params(colors=PALETTE["subtext"], labelsize=9)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        if ax.get_title():
            ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["border"])
        ax.grid(color=PALETTE["border"], linewidth=0.5, linestyle="--", alpha=0.6)


def _output_dir() -> Path:
    d = Path(os.getcwd()) / "ml_trainer_plots"
    d.mkdir(exist_ok=True)
    return d


def _save(fig: plt.Figure, name: str) -> str:
    path = _output_dir() / name
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path)


def register(mcp: FastMCP) -> None:
    """Register all visualization tools on the given FastMCP server instance."""

    # ------------------------------------------------------------------ #
    #  1. Dataset overview dashboard                                       #
    # ------------------------------------------------------------------ #
    @mcp.tool()
    def plot_dataset_overview(output_filename: str = "dataset_overview.png") -> str:
        """Generate a 4-panel dataset overview: distributions, correlation
        heatmap, missing-values bar, and a pair-plot of numeric columns.

        Saves a PNG to ./ml_trainer_plots/ and returns the file path.

        Args:
            output_filename: Name for the saved PNG file.
        """
        df = state.require_dataframe()
        numeric = df.select_dtypes(include="number")

        if numeric.empty:
            raise ValueError("No numeric columns to visualize.")

        ncols = min(len(numeric.columns), 4)
        fig = plt.figure(figsize=(16, 12), facecolor=PALETTE["bg"])
        fig.suptitle(
            "Dataset Overview",
            color=PALETTE["text"], fontsize=16, fontweight="bold", y=0.98
        )

        gs = gridspec.GridSpec(3, ncols, figure=fig, hspace=0.45, wspace=0.35)

        # Row 0 — distribution histogram per numeric column (up to 4)
        cols_to_plot = list(numeric.columns[:4])
        for i, col in enumerate(cols_to_plot):
            ax = fig.add_subplot(gs[0, i])
            ax.hist(numeric[col].dropna(), bins=20,
                    color=PALETTE["accent"], edgecolor=PALETTE["bg"], alpha=0.85)
            ax.set_title(col, fontsize=10)
            ax.set_xlabel("value", fontsize=8)
            ax.set_ylabel("count", fontsize=8)
            _apply_theme(fig, ax)

        # Row 1 — correlation heatmap (spans all columns)
        ax_heat = fig.add_subplot(gs[1, :])
        corr = numeric.corr()
        mask = np.zeros_like(corr, dtype=bool)
        mask[np.triu_indices_from(mask)] = True
        cmap = sns.diverging_palette(220, 10, as_cmap=True)
        sns.heatmap(
            corr, mask=mask, cmap=cmap, center=0, annot=True, fmt=".2f",
            linewidths=0.5, linecolor=PALETTE["border"],
            ax=ax_heat,
            annot_kws={"size": 8, "color": PALETTE["text"]},
            cbar_kws={"shrink": 0.8},
        )
        ax_heat.set_title("Correlation Heatmap", color=PALETTE["text"], fontsize=11)
        ax_heat.tick_params(colors=PALETTE["subtext"], labelsize=8)
        ax_heat.set_facecolor(PALETTE["panel"])
        fig.patch.set_facecolor(PALETTE["bg"])

        # Row 2 — missing values bar chart (spans all columns)
        ax_miss = fig.add_subplot(gs[2, :])
        missing = df.isna().sum().sort_values(ascending=False)
        colors = [PALETTE["accent3"] if v > 0 else PALETTE["accent2"] for v in missing]
        bars = ax_miss.bar(missing.index, missing.values, color=colors, edgecolor=PALETTE["bg"])
        ax_miss.set_title("Missing Values per Column", color=PALETTE["text"], fontsize=11)
        ax_miss.set_xlabel("Column", fontsize=9)
        ax_miss.set_ylabel("Missing count", fontsize=9)
        ax_miss.tick_params(axis="x", rotation=30, labelsize=8)
        for bar, val in zip(bars, missing.values):
            if val > 0:
                ax_miss.text(bar.get_x() + bar.get_width() / 2, val + 0.1,
                             str(val), ha="center", va="bottom",
                             color=PALETTE["text"], fontsize=8)
        _apply_theme(fig, ax_miss)

        return _save(fig, output_filename)

    # ------------------------------------------------------------------ #
    #  2. Model performance dashboard                                      #
    # ------------------------------------------------------------------ #
    @mcp.tool()
    def plot_model_performance(
        test_size: float = 0.2,
        random_state: int = 42,
        output_filename: str = "model_performance.png",
    ) -> str:
        """Generate a 4-panel model performance dashboard:
        actual vs predicted scatter, residuals vs predicted, residual
        distribution, and feature importance / coefficients.

        Saves a PNG to ./ml_trainer_plots/ and returns the file path.

        Args:
            test_size: Fraction of data held out for the evaluation plots.
            random_state: Seed for reproducibility.
            output_filename: Name for the saved PNG file.
        """
        df = state.require_dataframe()
        trained = state.require_model()

        combined = pd.concat(
            [df[trained.feature_columns], df[trained.target]], axis=1
        ).dropna()
        X = combined[trained.feature_columns].values
        y = combined[trained.target].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        eval_model = clone(trained.estimator)
        eval_model.fit(X_train, y_train)
        preds = eval_model.predict(X_test)
        residuals = y_test - preds

        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.suptitle(
            f"Model Performance — {trained.kind.replace('_', ' ').title()}"
            f" → {trained.target}",
            color=PALETTE["text"], fontsize=15, fontweight="bold", y=0.99,
        )

        # Panel 1 — Actual vs Predicted
        ax = axes[0, 0]
        ax.scatter(y_test, preds, color=PALETTE["accent"], alpha=0.75,
                   edgecolors=PALETTE["bg"], s=60, linewidths=0.5)
        lo, hi = min(y_test.min(), preds.min()), max(y_test.max(), preds.max())
        ax.plot([lo, hi], [lo, hi], color=PALETTE["accent3"],
                linewidth=1.5, linestyle="--", label="Perfect fit")
        ax.set_xlabel("Actual", fontsize=10)
        ax.set_ylabel("Predicted", fontsize=10)
        ax.set_title("Actual vs Predicted", fontsize=11)
        ax.legend(fontsize=8, facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"], edgecolor=PALETTE["border"])

        # Panel 2 — Residuals vs Predicted
        ax2 = axes[0, 1]
        ax2.scatter(preds, residuals, color=PALETTE["accent2"], alpha=0.75,
                    edgecolors=PALETTE["bg"], s=60, linewidths=0.5)
        ax2.axhline(0, color=PALETTE["accent3"], linewidth=1.5, linestyle="--")
        ax2.set_xlabel("Predicted", fontsize=10)
        ax2.set_ylabel("Residual", fontsize=10)
        ax2.set_title("Residuals vs Predicted", fontsize=11)

        # Panel 3 — Residual distribution
        ax3 = axes[1, 0]
        ax3.hist(residuals, bins=20, color=PALETTE["accent"],
                 edgecolor=PALETTE["bg"], alpha=0.85)
        ax3.axvline(0, color=PALETTE["accent3"], linewidth=1.5, linestyle="--")
        ax3.set_xlabel("Residual", fontsize=10)
        ax3.set_ylabel("Count", fontsize=10)
        ax3.set_title("Residual Distribution", fontsize=11)

        # Panel 4 — Feature importance / coefficients
        ax4 = axes[1, 1]
        if trained.kind == "random_forest":
            importances = trained.estimator.feature_importances_
            label = "Feature Importance"
        else:
            importances = trained.estimator.coef_
            label = "Coefficient"

        order = np.argsort(np.abs(importances))[::-1]
        feat_names = [trained.feature_columns[i] for i in order]
        feat_vals  = [importances[i] for i in order]
        bar_colors = [PALETTE["accent2"] if v >= 0 else PALETTE["accent3"]
                      for v in feat_vals]

        ax4.barh(feat_names, feat_vals, color=bar_colors,
                 edgecolor=PALETTE["bg"], linewidth=0.5)
        ax4.axvline(0, color=PALETTE["border"], linewidth=0.8)
        ax4.set_xlabel(label, fontsize=10)
        ax4.set_title(label + " by Feature", fontsize=11)
        ax4.invert_yaxis()

        _apply_theme(fig, axes.flatten())
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        return _save(fig, output_filename)

    # ------------------------------------------------------------------ #
    #  3. Learning-curve plot                                              #
    # ------------------------------------------------------------------ #
    @mcp.tool()
    def plot_learning_curve(
        cv_folds: int = 5,
        output_filename: str = "learning_curve.png",
    ) -> str:
        """Plot a learning curve showing train vs cross-validation score as
        the training-set size grows. Helps diagnose underfitting/overfitting.

        Saves a PNG to ./ml_trainer_plots/ and returns the file path.

        Args:
            cv_folds: Number of cross-validation folds.
            output_filename: Name for the saved PNG file.
        """
        from sklearn.model_selection import learning_curve

        df = state.require_dataframe()
        trained = state.require_model()

        combined = pd.concat(
            [df[trained.feature_columns], df[trained.target]], axis=1
        ).dropna()
        X = combined[trained.feature_columns].values
        y = combined[trained.target].values

        n_samples = len(X)
        train_sizes_abs, train_scores, val_scores = learning_curve(
            clone(trained.estimator), X, y,
            cv=min(cv_folds, n_samples),
            scoring="r2",
            train_sizes=np.linspace(0.2, 1.0, min(8, n_samples - 1)),
            n_jobs=-1,
        )

        train_mean = train_scores.mean(axis=1)
        train_std  = train_scores.std(axis=1)
        val_mean   = val_scores.mean(axis=1)
        val_std    = val_scores.std(axis=1)

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle("Learning Curve (R²)", color=PALETTE["text"],
                     fontsize=14, fontweight="bold")

        ax.plot(train_sizes_abs, train_mean, color=PALETTE["accent"],
                marker="o", linewidth=2, label="Train score")
        ax.fill_between(train_sizes_abs,
                        train_mean - train_std, train_mean + train_std,
                        alpha=0.15, color=PALETTE["accent"])

        ax.plot(train_sizes_abs, val_mean, color=PALETTE["accent2"],
                marker="s", linewidth=2, label="CV score")
        ax.fill_between(train_sizes_abs,
                        val_mean - val_std, val_mean + val_std,
                        alpha=0.15, color=PALETTE["accent2"])

        ax.set_xlabel("Training examples", fontsize=11)
        ax.set_ylabel("R² score", fontsize=11)
        ax.legend(fontsize=10, facecolor=PALETTE["panel"],
                  labelcolor=PALETTE["text"], edgecolor=PALETTE["border"])
        ax.set_ylim(bottom=min(val_mean.min() - 0.1, -0.05))
        _apply_theme(fig, ax)

        return _save(fig, output_filename)