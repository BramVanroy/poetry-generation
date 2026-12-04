# Poetry Generation

[![CI](https://github.com/BramVanroy/poetry-generation/actions/workflows/ci.yml/badge.svg)](https://github.com/BramVanroy/poetry-generation/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/BramVanroy/poetry-generation/branch/main/graph/badge.svg)](https://codecov.io/gh/BramVanroy/poetry-generation)
[![Docs](https://github.com/BramVanroy/poetry-generation/actions/workflows/docs.yml/badge.svg)](https://bramvanroy.github.io/poetry-generation/)

Generating rhyming poetry with language models, without asking the model to write a poem, by force-decoding certain tokens and forbidding others,
and by scoring generated lines on a number of criteria.

## Example

<!-- --8<-- [start:example] -->
A poem from `run_poet.py` with the prompt "An old, silent", no topic, the line lengths 11-6-8-11-6-8 and the rhyme scheme A-B-A-B-C-B (32 candidates per line):

```text
An old, silent man was standing at attention.
He waved his hand in front
of him and began to mention
details he hadn't heard before – the hunt
that had taken place
two hundred years ago with such blunt
```

The lines rhyme as the scheme asks: "attention" rhymes with "mention", and "front" with "hunt" and "blunt". The poems are not always this good: forced rhyme words can sound odd.
<!-- --8<-- [end:example] -->

## Documentation

Full documentation is available at [bramvanroy.github.io/poetry-generation](https://bramvanroy.github.io/poetry-generation/).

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
`scripts/run_poet.py` writes a poem. It uses a topic model (an NMF file) of English. By default, it downloads one from the Hugging Face dataset [tenacity-erc/poetry-nmf-en](https://huggingface.co/datasets/tenacity-erc/poetry-nmf-en), which comes from [timvdc/poetry](https://github.com/timvdc/poetry).

With the default settings it writes a six-line poem about "art" that starts with "An old, silent":

```bash
uv run python scripts/run_poet.py
```

Your own prompt, line lengths (in syllables), rhyme scheme and topic:

```bash
uv run python scripts/run_poet.py "The sea at night" -l 8-8-8-8 -r A-B-A-B --topic sea
```

To use your own topic model, make one with `build_nmf.py` (see "Scripts") and pass it with `--nmf-file`. Its words also limit which words can be used as rhyme words, so train it on a large English text. Use `--topic ""` for a poem without a topic. Fewer candidates per line (for example `-n 32`) is much faster but gives weaker poems. Run `--help` for all options.
<!-- --8<-- [end:usage] -->

## Scripts

<!-- --8<-- [start:scripts] -->
Both scripts list their options with `--help`.

| Script | What it does | Example |
| --- | --- | --- |
| `run_poet.py` | Writes a poem (see "Usage") | `uv run python scripts/run_poet.py` |
| `build_nmf.py` | Trains a topic model (NMF) on a text file or Hugging Face dataset and saves it for `run_poet.py` | `uv run python scripts/build_nmf.py Salesforce/wikitext data/my_nmf.json.gz --dataset-config wikitext-103-raw-v1 --num-topics 100` |
<!-- --8<-- [end:scripts] -->

## How it works

<!-- --8<-- [start:how-it-works] -->
The language model is never asked to write a poem. It continues the prompt as ordinary text, and the code controls the generation, so that the text follows the line lengths and the rhyme scheme.

A poem is written one line at a time. The rhyme scheme sets the number of lines: "A-B-A-B" gives four lines. For each line, the steps are:

1. Prompt. The model gets the poem so far as one piece of text, with spaces between the lines. For the first line, the prompt is the start of that line.
2. Candidates. The model writes many possible lines at once (1024 by default, set with `-n`), by sampling.
3. Rules during generation. While the model writes, these rules change which next word it can pick:
   - A line stops as soon as it has the required number of syllables. Words that go over the limit are cut off.
   - A line cannot start with punctuation. From the second line on, it also cannot start in the middle of a word.
   - The topic nudges the model towards words of that topic, such as "painting" for "art". This only happens when the model is unsure about the next word, so that the text stays fluent.
   - If the line has to rhyme with an earlier line, then near the end of the line only rhyming words are allowed. For example, after a line that ends on "night", the last word must be a word such as "light" or "sight". The rhyme words come from the CMU pronouncing dictionary (American English) and are limited to common words.
4. Filter. Candidates that end on a weak word (such as "the", "of" or "and") or on a broken word are removed, unless no candidate is left.
5. Scores. Every candidate gets a score for each of these:
   - How natural the line is for the model, on its own and as part of the poem.
   - How natural its last word is after the rest of the poem. Forced rhyme words often sound odd, so this score helps to pick rhymes that fit.
   - Whether it rhymes when it has to. The first line of a rhyme pair scores higher if its last word has many rhyming words, so that the next line can rhyme more easily.
   - How close the meaning is to the poem so far and to the line before it.
   - How close the number of syllables is to the goal.
6. Choice. The scores are scaled to the same range and combined with weights (set in `run_poet.py`). The candidate with the best total becomes the line.

Then the next line starts at step 1, with the new line added to the prompt.
<!-- --8<-- [end:how-it-works] -->

## Development

<!-- --8<-- [start:development] -->
| Command | What it does |
| --- | --- |
| `make test` | Run tests and doctests with coverage |
| `make quality` | Lint and format checks (no changes) |
| `make style` | Auto-fix lint issues and reformat |
| `make docs` | Live preview of the documentation |

The version number comes from git tags such as `v1.2.3`.
<!-- --8<-- [end:development] -->

## License

Apache-2.0. See [LICENSE](LICENSE).
