from transformers import LogitsProcessor


class MeterLogitsProcessor(LogitsProcessor):
    """"""
    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        pass
        return scores

