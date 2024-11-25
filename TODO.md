# TODO
- [ ] build beam search like progression based on our scoring scheme
- [ ] add POS n-gram perplexity scoring? Perhaps even just probability scoring of the last n-gram of the line to see how probable it is to end the line like that
- [ ] topic model ook als metriek (bv. "hoeveel topicwoorden in output")
- [ ] check if bug with syllable score? Seems always 0.0
- [ ] check why ppl is larger for lines than for full poem. Would expected larger ppl for longer text
- [ ] investigate why sometimes the start of sentences seem "cut-off".
- [ ] enable configuration through config json/yaml files
- [ ] rhyming has to be different

# Ideas

To improve the quality of the generated poetry, you can consider implementing the following creative constraints and evaluation methods:

## Constraints and Priors

- Coherence
   - Topic modeling: use a topic model to ensure that the generated lines stay on topic. (Latent Dirichlet Allocation?)
   - Contextual embeddings: use embeddings from models to ensure that each line is semantically related to the previous lines. (But maybe better suited for evaluation?) 
- Lexical diversity constraints
   - Synonym replacement: use a thesaurus to replace common words with synonyms to enhance lexical diversity
   - [MASK] Filling: use a masked language model to fill in masked tokens to diversify the vocabulary
- Syntactic Constraints
   - POS tagging and dependency parsing for grammaticality? (But maybe unwanted to allow for more creative freedom)


## Evaluation Methods

- Add Flesch-Kincaid readability?
- Semamtic similarity between previous line(s) and newly generated line, higher cosine similarity = better
- Come up with a "rhyme density" metric so that internal rhyme also get rewarded
