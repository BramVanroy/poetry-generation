import torch
from transformers import LogitsProcessor, PreTrainedTokenizer


class DisableEosLogits(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        *args,
        **kwargs,
    ):
        """Initialize the processor, which sets the score of the EOS token to minus infinity at every step.

        Args:
            tokenizer: Pretrained tokenizer whose EOS token is disabled.
            *args (Any): Additional args to pass to the superclass.
            **kwargs (Any): Additional kwargs to pass to the superclass.

        Raises:
            ValueError: If the tokenizer has no EOS token.
        """
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        if self.eos_token_id is None:
            raise ValueError("The tokenizer must have an EOS token defined.")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        scores[:, self.eos_token_id] = -torch.inf
        return scores
