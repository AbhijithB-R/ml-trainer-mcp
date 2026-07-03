# ML Trainer MCP

An MCP server that lets AI assistants like Claude train and evaluate machine
learning models through natural conversation — no code required.

Ask your AI assistant things like:
> *"Load my sales.csv, train a model to predict revenue, and show me which factors matter most."*

It runs real scikit-learn code on your data and reports back in plain English,
with charts if you ask.

---

## Install

```bash
pip install ml-trainer-mcp
```

---

## Available Tools

| Tool | What it does |
|---|---|
| `load_csv(path)` | Load a CSV file as the active dataset |
| `dataset_info()` | Shape, dtypes, and summary stats |
| `list_columns()` | List column names |
| `missing_values()` | Report missing values per column |
| `train_linear_regression(target)` | Train a linear regression model |
| `train_random_forest(target, ...)` | Train a random forest regressor |
| `evaluate_model(test_size)` | Evaluate model on a held-out test split |
| `predict(input_data)` | Predict on a single new row |
| `feature_importance()` | Feature importances or coefficients |
| `plot_dataset_overview()` | Distributions, correlation heatmap, missing values chart |
| `plot_model_performance()` | Actual vs predicted, residuals, feature importance chart |
| `plot_learning_curve()` | Train vs CV score as training size grows |

---

## Connect to Claude Desktop

### Step 1 — Install the package

```bash
pip install ml-trainer-mcp
```

### Step 2 — Open Claude Desktop's config file

Open Claude Desktop, then go to **Settings → Developer → Edit Config**.

This opens (or creates) the config file at:

| OS | Path |
|---|---|
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |
| macOS | `~/Library/Application Support/Claude/claude_desktop_config.json` |

### Step 3 — Add the server entry

Paste this into the config file:

```json
{
  "mcpServers": {
    "ml-trainer": {
      "command": "ml-trainer-mcp",
      "args": []
    }
  }
}
```

If you already have other MCP servers configured, just add the `"ml-trainer"` block
inside the existing `"mcpServers"` object — don't replace the whole file.

### Step 4 — Restart Claude Desktop

Quit Claude Desktop completely and reopen it. The server starts as a background process.

### Step 5 — Verify it connected

Look for a **hammer icon** at the bottom of a new chat window — click it to see the
list of tools. You should see all 12 tools listed above.

### Step 6 — Start talking

```
Load /path/to/your/data.csv, train a random forest to predict price, 
evaluate it, and show me a performance chart.
```

---

## Test Without Claude Desktop — MCP Inspector

The MCP Inspector is a browser-based UI that lets you call tools interactively,
exactly like an AI assistant would, without needing Claude Desktop at all.

```bash
# Install the MCP CLI if you don't have it
pip install mcp[cli]

# Launch the inspector against your server
mcp dev src/ml_trainer_mcp/server.py
```

This opens a browser tab at `http://localhost:5173` where you can:
- See all 12 available tools listed on the left
- Click any tool, fill in its arguments, and run it
- See the real output exactly as Claude would see it

It's the fastest way to verify your server is working correctly.

---

## Test With a Python Script

No browser? Run the included demo script instead:

```bash
pip install ml-trainer-mcp
python simple_demo.py
```

Contents of `simple_demo.py` — copy and save this file:

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from ml_trainer_mcp.state import state, TrainedModel
from ml_trainer_mcp.tools.training import _prepare_features

# Sample housing dataset
data = {
    "sqft":      [1200, 1500, 1800, 2200, 950, 1650, 2400, 1100, 2000, 1750],
    "bedrooms":  [2, 3, 3, 4, 1, 3, 4, 2, 3, 3],
    "bathrooms": [1, 2, 2, 3, 1, 2, 3, 1, 2, 2],
    "age_years": [15, 10, 8, 5, 25, 12, 3, 20, 7, 9],
    "price":     [210000, 265000, 310000, 395000, 150000,
                  280000, 420000, 190000, 350000, 300000],
}
df = pd.DataFrame(data)
state.set_dataframe(df, "housing.csv")

X, y, feature_columns = _prepare_features(df, target="price")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)
state.set_model(TrainedModel(
    kind="random_forest", estimator=model,
    target="price", feature_columns=feature_columns,
))

# Feature importance
importances = sorted(
    zip(feature_columns, model.feature_importances_),
    key=lambda p: p[1], reverse=True,
)
print("Feature importance:")
for name, score in importances:
    print(f"  {name}: {score:.4f}")

# Predict a new house
import pandas as pd
new_house = pd.DataFrame([{"sqft": 1700, "bedrooms": 3, "bathrooms": 2, "age_years": 9}])
price = model.predict(new_house[feature_columns])[0]
print(f"\nPredicted price for 1700 sqft, 3bd/2ba, 9yr old: ${price:,.0f}")
```

---

## Future Roadmap

- AutoML model comparison
- Save / load trained models
- Hyperparameter tuning
- Classification and clustering support
- More visualization types

---

## Author

**Abhijith BR** — [GitHub](https://github.com/AbhijithB-R/ml-trainer-mcp) · [PyPI](https://pypi.org/project/ml-trainer-mcp/)

## License

MIT