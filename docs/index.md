# Poetry Generation

Generating poetry with LLMs.

## Installation

Install [uv](https://docs.astral.sh/uv/) first. The project needs Python 3.11 or 3.12, and uv uses 3.12 by default.

```bash
git clone https://github.com/BramVanroy/poetry-generation.git
cd poetry-generation
uv sync
uv run pre-commit install
```

## Development

| Command | What it does |
| --- | --- |
| `make test` | Run tests and doctests with coverage |
| `make quality` | Lint and format checks (no changes) |
| `make style` | Auto-fix lint issues and reformat |
| `make docs` | Live preview of the documentation |
