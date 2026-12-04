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

`scripts/run_poet.py` writes a poem. It needs three data files in `data/` (or in the folder that you pass with `--data-dir`): `rhymeDictionary_en.pickle`, `rhymeDictionary_inv_en.pickle` and `nmf_en_d100_vocab.pickle`.

With the default settings it writes a six-line poem about "art" that starts with "An old, silent":

```bash
uv run python scripts/run_poet.py
```

Your own prompt, line lengths (in syllables), rhyme scheme and topic:

```bash
uv run python scripts/run_poet.py "The sea at night" -l 8-8-8-8 -r A-B-A-B --topic sea
```

Use `--topic ""` for a poem without a topic. Fewer candidates per line (for example `-n 32`) is much faster but gives weaker poems. Run `--help` for all options.

## Scripts

Every script except `steering.py` lists its options with `--help`.

| Script | What it does | Example |
| --- | --- | --- |
| `run_poet.py` | Writes a poem (see "Usage") | `uv run python scripts/run_poet.py` |
| `build_nmf.py` | Trains a topic model (NMF) on a dataset and prints a few topics. It does not save the model yet. | `uv run python scripts/build_nmf.py corpus.txt --num-topics 100` |
| `hf_dataset_to_text.py` | Writes one text column of a Hugging Face dataset to a text file | `uv run python scripts/hf_dataset_to_text.py <dataset> out.txt` |
| `preprocess_spacy.py` | Turns text files into tokens, part-of-speech tags, dependency labels or lemmas with spaCy | `uv run python scripts/preprocess_spacy.py in.txt out.txt -p token -p lemma` |
| `talk.py` | Chats with a Hugging Face model in the terminal | `uv run python scripts/talk.py <model>` |
| `steering.py` | Experiment that steers GPT-2 towards a concept ("cat") with a sparse autoencoder. Its settings are set inside the script. | `uv run python scripts/steering.py` |

## How it works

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
