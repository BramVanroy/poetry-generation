# Poetry generation *without prompting for it*

Generating rhyming poetry with language models, without asking the model to write a poem, by force-decoding certain tokens and forbidding others,
and by scoring generated lines on a number of criteria.

[![CI](https://github.com/BramVanroy/poetry-generation/actions/workflows/ci.yml/badge.svg)](https://github.com/BramVanroy/poetry-generation/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/BramVanroy/poetry-generation/branch/main/graph/badge.svg)](https://codecov.io/gh/BramVanroy/poetry-generation)
[![Docs](https://github.com/BramVanroy/poetry-generation/actions/workflows/docs.yml/badge.svg)](https://bramvanroy.github.io/poetry-generation/)

<!-- --8<-- [start:example] -->
```
An old, silent man was standing at attention.
He waved his hand in front
of him and began to mention
details he hadn't heard before – the hunt
that had taken place
two hundred years ago with such blunt
```

*A poem from `run_poet.py` with the prompt "An old, silent", no topic, the line lengths 11-6-8-11-6-8 and the rhyme scheme A-B-A-B-C-B (32 candidates per line)*
<!-- --8<-- [end:example] -->

## Documentation

The documentation at [bramvanroy.github.io/poetry-generation](https://bramvanroy.github.io/poetry-generation/) explains [how it works](https://bramvanroy.github.io/poetry-generation/how-it-works/) and has the [development commands](https://bramvanroy.github.io/poetry-generation/#development).

## Installation

<!-- --8<-- [start:installation] -->
Install [uv](https://docs.astral.sh/uv/) first. The project needs Python 3.11 or 3.12, and uv uses 3.12 by default.

```bash
git clone https://github.com/BramVanroy/poetry-generation.git
cd poetry-generation
uv sync
uv run pre-commit install
```
<!-- --8<-- [end:installation] -->

## Usage

<!-- --8<-- [start:usage] -->
`scripts/run_poet.py` writes a poem. It uses a topic model (an NMF file) of English. By default, it downloads one from the Hugging Face dataset [tenacity-erc/poetry-nmf-en-gutenberg](https://huggingface.co/datasets/tenacity-erc/poetry-nmf-en-gutenberg), which was trained with `build_nmf.py` on English books from [Project Gutenberg](https://www.gutenberg.org/). A model trained on web text from [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) is in [tenacity-erc/poetry-nmf-en-fw](https://huggingface.co/datasets/tenacity-erc/poetry-nmf-en-fw).

With the default settings it writes a six-line poem about "sea" that starts with "An old, silent":

```bash
uv run python scripts/run_poet.py
```

Your own prompt, line lengths (in syllables), rhyme scheme and topic:

```bash
uv run python scripts/run_poet.py "The sea at night" -l 8-8-8-8 -r A-B-A-B --topic sea
```

To use your own topic model, make one with `build_nmf.py` (see "Scripts") and pass it with `--nmf-file`. Its words also limit which words can be used as rhyme words, so train it on a large English text. Use `--topic ""` for a poem without a topic. Fewer candidates per line (for example `-n 32`) is much faster but gives weaker poems. Run `--help` for all options.
<!-- --8<-- [end:usage] -->

## Demo

`app/` holds a Gradio demo for Hugging Face Spaces (ZeroGPU). It writes the poem line by line and shows the best candidates of every line with their scores. To run it locally:

```bash
uv run --with gradio==6.17.3 --with spaces python app/app.py
```

The workflow `sync-to-hf.yml` uploads the demo to the Space `BramVanroy/poetry-generation` on every push to `main` that changes `app/` or `src/poetry_gen/`. It needs the repository secret `HF_TOKEN` (a token with write access), and the repository variable `HF_SPACE_ID` can name another Space.

## Scripts

<!-- --8<-- [start:scripts] -->
Both scripts list their options with `--help`.

| Script | What it does | Example |
| --- | --- | --- |
| `run_poet.py` | Writes a poem (see "Usage") | `uv run python scripts/run_poet.py` |
| `build_nmf.py` | Trains a topic model (NMF) on a text file or Hugging Face dataset and saves it for `run_poet.py` | `uv run python scripts/build_nmf.py Salesforce/wikitext data/my_nmf.json.gz --dataset-config wikitext-103-raw-v1 --num-topics 100` |
<!-- --8<-- [end:scripts] -->

## License

Apache-2.0. See [LICENSE](LICENSE).
