# TODO
- [ ] build beam search like progression based on our scoring scheme
- [ ] make "rhyme every" dynamic based on the rhyming scheme (or just in general), e.g. allow a list of ints that must be same size as rhyme_scheme
- [ ] add POS n-gram perplexity scoring? Perhaps even just probability scoring of the last n-gram of the line to see how probable it is to end the line like that
- [ ] topic model ook als metriek (bv. "hoeveel topicwoorden in output")
- [ ] check if bug with syllable score? Seems always 0.0
- [ ] check why ppl is larger for lines than for full poem. Would expected larger ppl for longer text
- [ ] investigate why sometimes the start of sentences seem "cut-off". Perhaps because one line is chosen for t