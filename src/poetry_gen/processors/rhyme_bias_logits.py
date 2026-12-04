import torch
from transformers import LogitsProcessor, PreTrainedTokenizer

from poetry_gen.metrics import SyllableCountMetric


class RhymeBiasLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        syllable_metric: SyllableCountMetric,
        rhyme_words: list[str],
        line_len_goal: int,
        prompt_length: int,
    ):
        """Make a line end on a rhyme word. With one syllable left, only rhyme words of one syllable may follow. With
        two left, rhyme words of two syllables and (if a rhyme word of one syllable exists) any word of one syllable
        may follow. After a rhyme word that completes the line, the sequence ends. For example, with goal 8, rhyme
        words ["light", "delight"] and the line "we walked home in the fading" (7 syllables), the next token must be
        " light". Only rhyme words that are one token after a space count, and the tokenizer must be GPT2-like.

        Args:
            tokenizer: Pretrained tokenizer. Must have an EOS token.
            syllable_metric: Metric to use for counting syllables.
            rhyme_words: Words that may end the line.
            line_len_goal: Number of syllables of the line.
            prompt_length: Length of the prompt (i.e. the poem up to this line) as measured by no. subword tokens.
        """
        self.tokenizer = tokenizer
        self.syllable_metric = syllable_metric
        self.line_len_goal = line_len_goal
        self.prompt_length = prompt_length

        rhyme_ids: dict[int, list[int]] = {1: [], 2: []}
        self.rhyme_token_ids = set()
        for word in rhyme_words:
            token_ids = tokenizer.encode(f" {word}", add_special_tokens=False)
            if len(token_ids) == 1:
                rhyme_ids.setdefault(syllable_metric.count_syllables_pyphen(word), []).append(token_ids[0])
                self.rhyme_token_ids.add(token_ids[0])
        if rhyme_ids[1]:
            rhyme_ids[2] += [
                token_id
                for token, token_id in tokenizer.get_vocab().items()
                if token.startswith("Ġ")
                and token[1:].isalpha()
                and syllable_metric.count_syllables_pyphen(token[1:]) == 1
            ]
        self.allowed_ids = {left: torch.LongTensor(rhyme_ids[left]) for left in (1, 2) if rhyme_ids[left]}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for seq_idx, sequence in enumerate(input_ids):
            text = self.tokenizer.decode(sequence[self.prompt_length :], skip_special_tokens=True).strip()
            remaining = self.line_len_goal - self.syllable_metric.count_syllables_pyphen(text)

            if remaining <= 0 and sequence[-1].item() in self.rhyme_token_ids:
                scores[seq_idx] = -torch.inf
                scores[seq_idx, self.tokenizer.eos_token_id] = 0.0
            elif remaining in self.allowed_ids:
                allowed_ids = self.allowed_ids[remaining].to(scores.device)
                # Other processors (e.g. no_repeat_ngram_size) can have excluded all allowed tokens already.
                if torch.isfinite(scores[seq_idx, allowed_ids]).any():
                    mask = torch.full_like(scores[seq_idx], -torch.inf)
                    mask[allowed_ids] = 0.0
                    scores[seq_idx] = scores[seq_idx] + mask

        return scores
