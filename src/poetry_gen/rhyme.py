from transformers import LogitsProcessor


class RhymeLogitsProcessor(LogitsProcessor):
    """"""
    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        # In the generated sequence, find the token (at the correct distance) that contains the coda to rhyme with
        # rhyme_coda = get_rhyme_suffix

        # Find the possibilities that could form the current rhyme
        # pass

        # Encourage the model to generate the rhyme word by increasing its logit
        # scores[:, rhyme_suffix_tokens] += 100.0

        return scores

