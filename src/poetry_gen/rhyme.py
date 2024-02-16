import pickle
from collections import defaultdict, Counter
from itertools import cycle
from math import floor
from os import PathLike
from pathlib import Path

import torch

from poetry_gen.utils import count_syllables
from transformers import LogitsProcessor, PreTrainedTokenizer


"""
Tweede laten rijmen, eerste net niet
Bij missing: meer samplen
"""

class RhymeLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        f_word2rhyme: str | PathLike,
        f_rhyme2word: str | PathLike,
        rhyme_every: int = 7,
        rhyme_scheme: str = "AABB",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.word2rhyme = pickle.loads(Path(f_word2rhyme).read_bytes())
        self.rhyme2word = pickle.loads(Path(f_rhyme2word).read_bytes())

        self.rhyme_every = rhyme_every
        self.rhyme_scheme = rhyme_scheme
        self.rhymes = defaultdict(dict)
        self.rhyme_index_tracker = defaultdict(list)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        """
        TODO: because we do not generate syllables but subword units, we will sometimes miss the exact syllable count
        multiple and will need to adjust the rhyme index accordingly. So probably revise so that, at least in a first version,
        the rhyme is recalculated at every step
        TODO: let's start with batch_size=1 for simplicity.
        Args:
            input_ids:
            scores:
            **kwargs:

        Returns:

        """
        # In the generated sequence, find the token (at the correct distance) that contains the coda to rhyme with
        # rhyme_coda = get_rhyme_suffix
        for seq_id, seq_token_ids in enumerate(input_ids):
            text = self.tokenizer.decode(seq_token_ids)
            num_syllables = count_syllables(text)[0]
            print(seq_id, text, num_syllables)
            # Normal, with an exact multiple
            time_to_rhyme = num_syllables % self.rhyme_every == 0

            # Sometimes it is possible that we missed the exact multiple with longer words
            nearest_rhyme_idx = None
            if not time_to_rhyme:
                nearest_rhyme_idx = floor(num_syllables / self.rhyme_every)
                # Check whether the previous rhyme was actually done and recorded
                time_to_rhyme = nearest_rhyme_idx not in self.rhyme_index_tracker[seq_id]

            if time_to_rhyme:
                curr_rhyme_index = nearest_rhyme_idx if nearest_rhyme_idx is not None else num_syllables // self.rhyme_every

                if curr_rhyme_index in self.rhyme_index_tracker[seq_id]:
                    print("ALREADY RHYMED", curr_rhyme_index, self.rhyme_index_tracker[seq_id], self.rhymes[seq_id])
                    continue

                rhyme_letter = self.rhyme_scheme[curr_rhyme_index]  # E.g. "A" or "B" if the rhyme scheme is "ABAB"
                # Find the last word in the text and get its rhyme
                if rhyme_letter not in self.rhymes[seq_id]:
                    last_word = text.split()[-1]
                    # remove punctuation
                    last_word = last_word.strip(".,!?\"'`-:;()[]{}<>").lower().strip()
                    try:
                        # Only take the final coda of the word
                        # TODO: maybe we want to join the tuple for a bigger rhyming coda?
                        rhyme = self.word2rhyme[last_word][-1]
                    except KeyError:
                        # If the word is not in the dictionary, return all but the last token to sample anew
                        print("WORD NOT FOUND", last_word)
                        return scores[:, :-1]
                    self.rhymes[seq_id][rhyme_letter] = rhyme
                    print("NEW RHYME ADDED", rhyme_letter, rhyme)
                else:
                    rhyme = self.rhymes[seq_id][rhyme_letter]  # get the rhyme word from the dictionary
                    # Increase rhyme score for tokens that match the rhyme
                    rhyme_suffix_tokens = self.tokenizer.encode(rhyme)

                    print("MUST RHYME", rhyme_letter, rhyme)
                    scores[seq_id, rhyme_suffix_tokens] += 100.0
                self.rhyme_index_tracker[seq_id].append(curr_rhyme_index)
                print(self.rhyme_scheme, curr_rhyme_index, rhyme_letter, self.rhyme_index_tracker[seq_id], self.rhymes[seq_id])
        return scores
