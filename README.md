# TPO strategy

# Environemnt Initialization
Assume you have installed `uv` package manager inside your computer. If not, please follow `uv` website to install it properly. For MacOS user, you can install `uv` via `homebrew`
```
brew install uv
```
After installing `uv` in your local environment, you can sync the environment with the dependencies listed in `pyproject.toml` and activate the virtual environment by following commands.
```bash
uv sync
source .venv/bin/activate

```

# Run TPO Plot
```bash
uv run tpo_plot.py
```

# Run Backtest
```bash
uv run backtest.py
```
