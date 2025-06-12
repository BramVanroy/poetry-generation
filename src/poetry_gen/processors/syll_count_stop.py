import torch
from transformers import PreTrainedTokenizer, StoppingCriteria

from poetry_gen.metrics import SyllableCountMetric


class MaxSyllLineStopper(StoppingCriteria):
    """
    Stopping criteria for the rhyme model. Stops when the line has reached or exceeded the desired number of syllables.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        syllable_metric: SyllableCountMetric,
        prompt_length: int,
        line_len_goal: int = 7,
        *args,
        **kwargs,
    ):
        """
        Constructs the RhymeLineStopper StoppingCriteria.

        :param tokenizer: pretrained tokenizer
        :param syllable_metric: metric to use for counting syllables
        :param prompt_length: length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens
        :param line_len_goal: number of syllables after which to stop
        :param args: args to pass to the superclass
        :param kwargs: kwargs to pass to the superclass
        """
        self.syllable_metric = syllable_metric
        super().__init__(*args, **kwargs)

        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.rhyme_every = line_len_goal

    def __call__(self, input_ids: torch.LongTensor, *args, **kwargs) -> bool:
        """
        Checks if the stopping criteria is met *for the whole batch*.
        This method checks if all sequences in the batch have reached or exceeded the desired number of syllables.
        Afterwards we can trim lines that are too long.

        :param input_ids: the input ids of the generated text
        :param args: additional args
        :param kwargs: additional kwargs
        :return: True if all sequences in the batch have reached or exceeded the desired number of syllables, False otherwise.
        """
        do_stops = [False] * input_ids.shape[0]
        for seq_id, sequence in enumerate(input_ids):
            text = self.tokenizer.decode(sequence[self.prompt_length :]).strip()
            num_syllables = self.syllable_metric.count_syllables_pyphen(text)
            if num_syllables >= self.rhyme_every:
                do_stops[seq_id] = True

        retrurn all(do_stops)
