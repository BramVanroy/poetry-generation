---
title: Poetry without prompting
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.17.3
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Rhyming poems from a language model that is never asked
models:
  - openai-community/gpt2
  - openai-community/gpt2-medium
  - openai-community/gpt2-large
  - openai-community/gpt2-xl
  - sentence-transformers/all-MiniLM-L6-v2
datasets:
  - tenacity-erc/poetry-nmf-en-gutenberg
---

# Poetry without prompting

A demo of [poetry-generation](https://github.com/BramVanroy/poetry-generation). The language model continues a prompt as ordinary text, while the decoder enforces the syllable count and the rhyme. For every line, the demo shows the best candidates and their scores.

This folder is synced from the GitHub repository by `.github/workflows/sync-to-hf.yml`, which copies `src/poetry_gen` next to `app.py`. Make changes on GitHub.
