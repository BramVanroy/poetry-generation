import torch
from transformers import PreTrainedTokenizer, StoppingCriteria

from poetry_gen.utils import naive_count_syllables


class MaxSyllLineStopper(StoppingCriteria):
    """
    Stopping criteria for the rhyme model. Stops when the line has reached or exceeded the desired number of syllables.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        prompt_length: int,
        line_len_goal: int = 7,
        *args,
        **kwargs,
    ):
        """
        Constructs the RhymeLineStopper StoppingCriteria.

        :param tokenizer: pretrained tokenizer
        :param prompt_length: length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens
        :param line_len_goal: number of syllables after which to stop
        :param args: args to pass to the superclass
        :param kwargs: kwargs to pass to the superclass
        """
        super().__init__(*args, **kwargs)

        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.rhyme_every = line_len_goal

    def __call__(self, input_ids: torch.LongTensor, *args, **kwargs):
        text = self.tokenizer.decode(input_ids[0][self.prompt_length :]).strip()
        num_syllables = naive_count_syllables(text)[1]
        do_stop = num_syllables >= self.rhyme_every

        return do_stop
