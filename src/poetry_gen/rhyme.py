import pickle
from os import PathLike
from pathlib import Path

from transformers import LogitsProcessor, PreTrainedTokenizer

from poetry_gen.utils import count_syllables


class RhymeLogitsProcessor(LogitsProcessor):
    """"""
    def __init__(self, tokenizer: PreTrainedTokenizer, f_word2rhyme: str|PathLike, f_rhyme2word: str|PathLike, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.rhyme_every = 7
        self.word2rhyme = pickle.loads(Path(f_word2rhyme).read_bytes())
        self.rhyme2word = pickle.loads(Path(f_rhyme2word).read_bytes())

    def __call__(self, input_ids, scores, **kwargs):
        # In the generated sequence, find the token (at the correct distance) that contains the coda to rhyme with
        # rhyme_coda = get_rhyme_suffix
        for seq_id, seq_token_ids in enumerate(input_ids):
            text = self.tokenizer.decode(input_ids)
            min_syll, max_syll = count_syllables(text)


            # Find the possibilities that could form the current rhyme
            # pass

            # Encourage the model to generate the rhyme word by increasing its logit
            # scores[seq_id, rhyme_suffix_tokens] += 100.0

        return scores

