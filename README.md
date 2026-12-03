# Poetry Generation

Generating poetry with LLMs. This project is a work in progress.

## Installation

Install [uv](https://docs.astral.sh/uv/) first. The project needs Python 3.11 or 3.12, and uv uses 3.12 by default.

```bash
git clone https://github.com/BramVanroy/poetry-generation.git
cd poetry-generation
uv sync
uv run pre-commit install
```

## Usage

`scripts/run_poet.py` generates a poem. Its settings (such as the prompt, the rhyme scheme and the paths of the data files) are currently set inside the script. Edit them before you run it:

```bash
uv run python scripts/run_poet.py
```

## Development

| Command | What it does |
| --- | --- |
| `make test` | Run tests and doctests with coverage |
| `make quality` | Lint and format checks (no changes) |
| `make style` | Auto-fix lint issues and reformat |
| `make docs` | Live preview of the documentation |

The version number comes from git tags such as `v1.2.3`.

## License

Apache-2.0. See [LICENSE](LICENSE).
