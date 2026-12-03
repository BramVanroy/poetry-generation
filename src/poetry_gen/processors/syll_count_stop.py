import torch
from transformers import PreTrainedTokenizer, StoppingCriteria

from poetry_gen.metrics import SyllableCountMetric


class MaxSyllLineStopper(StoppingCriteria):
    """Stopping criteria for the rhyme model. Stops when the line has reached or exceeded the desired number of syllables."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        syllable_metric: SyllableCountMetric,
        line_len_goal: int = 7,
        prompt_length: int = 0,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        """Constructs the MaxSyllLineStopper StoppingCriteria.

        Args:
            tokenizer: Pretrained tokenizer.
            syllable_metric: Metric to use for counting syllables.
            line_len_goal: Number of syllables after which to stop.
            prompt_length: Length of the prompt (i.e. the poem up to this poem) as measured by no. subword tokens.
            verbose: If True, print the decoded text, syllable count and stop decision for each sequence.
            *args (Any): Args to pass to the superclass.
            **kwargs (Any): Kwargs to pass to the superclass.
        """
        super().__init__(*args, **kwargs)

        self.syllable_metric = syllable_metric
        self.tokenizer = tokenizer
        self.rhyme_every = line_len_goal
        self.prompt_length = prompt_length
        self.verbose = verbose

    def __call__(self, input_ids: torch.LongTensor, *args, **kwargs) -> bool:
        """Checks if the stopping criteria is met *for the whole batch*.
        This method checks if all sequences in the batch have reached or exceeded the desired number of syllables.
        Afterwards we can trim lines that are too long.

        Args:
            input_ids: The input ids of the generated text.
            *args (Any): Additional args.
            **kwargs (Any): Additional kwargs.

        Returns:
            True if all sequences in the batch have reached or exceeded the desired number of syllables, False otherwise.
        """
        do_stops = []
        for sequence in input_ids:
            text = self.tokenizer.decode(sequence[self.prompt_length :], skip_special_tokens=True).strip()
            num_syllables = self.syllable_metric.count_syllables_pyphen(text)
            do_stops.append(num_syllables >= self.rhyme_every)
            if self.verbose:
                print(f"Text: '{text}', Syllables: {num_syllables}, Stop: {do_stops[-1]}")

        all_length_reached = all(do_stops)
        if self.verbose:
            print(f"Stopping criteria: {all_length_reached} for input_ids: {input_ids.shape} with lengths: {do_stops}")
        return all_length_reached
