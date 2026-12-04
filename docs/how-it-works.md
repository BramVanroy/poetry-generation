# How it works

--8<-- "README.md:how-it-works"

## Settings that matter

| Setting | Where | Effect |
| --- | --- | --- |
| Candidates per line | `-n` in `run_poet.py` (default 1024) | More candidates give better lines but take longer. With 32 candidates, a six-line poem takes about 40 to 55 seconds on a CPU. |
| Metric weights | `metric_weights` in `run_poet.py` | How much each score counts. The rhyme score has the largest weight (0.4), followed by the naturalness of the last word (0.3) and the syllable count (0.3). |
| Topic strength | `floor` and `entropy_threshold` of `InfusePriorLogits` | The topic only acts when the model is unsure (entropy of at least 2.7 nats). A lower floor makes words outside the topic less likely, so the topic gets stronger. |
| Sampling | `generate_poem` call in `run_poet.py` | Temperature 0.9, repetition penalty 2.0, and no repeated 3-word sequences. |

## Limits

- English only. The rhymes come from an American English pronouncing dictionary, and the syllable count from `pyphen` for `en_US`.
- The rhyme step works best with GPT-2 style models. It only uses rhyme words that the tokenizer keeps as one token, and it finds word starts by the space marker of GPT-2 tokenizers.
- Forced rhyme words can sound unnatural. The score for a natural last word helps, but does not always prevent it.
- A topic must be one word from the vocabulary of the topic model.

