# TODO
- [ ] build beam search like progression based on our scoring scheme
- [ ] make "rhyme every" dynamic based on the rhyming scheme (or just in general), e.g. allow a list of ints that must be same size as rhyme_scheme
- [ ] implement topic modelling prior to generation based on entropy. When entropy is low, produce the most natural candidates but when entropy is high, produce more creative candidates based on the topic prior (https://github.com/timvdc/poetry/blob/3379b7a4e2a0fa9049800893e59a91c1dcb155fc/prior_sampling.py#L210-L216)
  - Idea:/problem: create "supported vocabulary" for each topic and use that to guide the generation? Build a trie based on the subwords for the given tokenizer?
- [ ] add POS n-gram perplexity scoring? Perhaps even just probability scoring of the last n-gram of the line to see how probable it is to end the line like that
- [ ] add a score based on linguistic annotations, e.g., whether the line contains a verb (and perhaps a subject, too)