# How it works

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
