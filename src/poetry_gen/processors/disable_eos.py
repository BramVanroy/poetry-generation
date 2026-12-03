import torch
from transformers import LogitsProcessor, PreTrainedTokenizer


class DisableEosLogits(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        *args,
        **kwargs,
    ):
        """Initialize the processor.

        :param tokenizer: pretrained tokenizer
        :param prompt_length: length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens
        :param rhyme_every: number of syllables after which to stop
        """
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        if self.eos_token_id is None:
            raise ValueError("The tokenizer must have an EOS token defined.")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        scores[:, self.eos_token_id] = -torch.inf
        return scores
