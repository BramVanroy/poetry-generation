import random
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import torch
from poetry_gen.poem import Poem
from poetry_gen.processors import RhymeLineStopper, RhymeLogitsProcessor
from poetry_gen.rhymer import Rhymer
from poetry_gen.utils import LineScore, naive_count_syllables
from torch._prims_common import DeviceLikeType  # noqa
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizer,
    StoppingCriteriaList,
)


@dataclass
class Poet:
    """
    TODO: instead of using a logit processor, we can just do the following:
    - see which words are needed to rhyme for a given line and calculate their individual syllable count
    - generate the line up to a certain point of syllables
    - fill in the rhyming candidates after the appropriate syllable count so that it is in line with rhyme_every
    - for the generated line, try all candidates and score them based on the ppl, rhyme, and syllable count, as usual
    """
    model_name: str
    rhymer: Rhymer
    rhyme_every: int = 7
    rhyme_scheme: str = "AABB"
    num_samples: int = 5
    verbose: bool = False
    model_init_kwargs: dict = field(default_factory=dict)
    tokenizer_init_kwargs: dict = field(default_factory=dict)
    model: PreTrainedModel = field(init=False)
    tokenizer: PreTrainedTokenizer = field(init=False)
    scheme2words: dict[str, list[str]] = field(init=False)

    def __post_init__(self):
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **self.model_init_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **self.tokenizer_init_kwargs)
        self.scheme2words = {letter: [] for letter in self.rhyme_scheme}

    def generate_poem(
        self,
        prompt: str,
        device: DeviceLikeType | None = None,
        auto_move_model: bool = True,
        gen_kwargs: dict | None = None,
    ) -> Poem:
        """
        Generate a poem from a prompt. The way to do this is to generate line by line in a poem and score each generated
        line. Then, we can use the scores to select the best line for each position in the poem, or select the best
        scoring line and continue from there. This is similar to beam search. Scores are assigned based on whether
        a line rhymes correctly according to the rhyme scheme, whether it has the correct number of syllables, and
        whether it has a good score according to the model. The number of lines to generate is determined by the rhyme
        scheme, e.g. AABB means 4 lines.

        :param prompt: initial text that serves as a prompt
        :param device: the device to use. If None, the default processing device is used (cuda if available, else cpu)
        :param auto_move_model: whether to automatically move the model to the device before generating the poem
        and back to cpu after generating the poem. Useful to not needlessly occupy GPU memory.
        :param gen_kwargs: additional model kwargs to pass to the model `.generate` call. Will add
        'max_new_tokens=50' by default.
        :return: the poem
        """
        if auto_move_model:
            self.model = self.model.to(self.get_processing_device(device))

        gen_kwargs = gen_kwargs or {"max_new_tokens": 50}

        all_opts_poem = []
        curr_best_poem = []
        success = True
        for letter_idx, rhyme_letter in enumerate(self.rhyme_scheme):
            all_opts_line = []
            must_rhyme = rhyme_letter in self.scheme2words and self.scheme2words[rhyme_letter]

            for sample_idx in range(self.num_samples):
                if self.verbose:
                    print(f"Generating line {letter_idx + 1}, sample #{sample_idx + 1}...")

                encoded = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

                logits_processor = None
                if must_rhyme:
                    # Randomly select a word from the list of options and remove it from the list
                    # so that it cannot be regenerated
                    # TODO: this will lead to errors when there are fewer options than needed for the rhyme scheme
                    # E.g., only two rhyme words when the rhyme schema has three lines with the same rhyme letter
                    rhyming_words = self.scheme2words[rhyme_letter]
                    suggested_rhyme_word = random.choice(rhyming_words)
                    rhyming_words.remove(suggested_rhyme_word)
                    self.scheme2words[rhyme_letter] = rhyming_words

                    if self.verbose:
                        print(f"L. {letter_idx + 1}.{sample_idx + 1} - target rhyme word: {suggested_rhyme_word}.")

                    logits_processor = RhymeLogitsProcessor(
                        tokenizer=self.tokenizer,
                        suggested_rhyme_word=suggested_rhyme_word,
                        rhyme_every=self.rhyme_every,
                        verbose=self.verbose,
                    )

                rhyme_stopper = RhymeLineStopper(
                    tokenizer=self.tokenizer,
                    line_idx=letter_idx,
                    prompt_length=encoded.input_ids.shape[-1],
                    rhyme_every=self.rhyme_every,
                    verbose=self.verbose,
                )

                with torch.inference_mode():
                    generated = self.model.generate(
                        **encoded,
                        logits_processor=LogitsProcessorList([logits_processor]) if must_rhyme else None,
                        stopping_criteria=StoppingCriteriaList([rhyme_stopper]),
                        pad_token_id=self.tokenizer.eos_token_id,
                        do_sample=True,
                        **gen_kwargs,
                    )
                generated_tokens = generated[0][encoded.input_ids.shape[-1] :]
                line = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

                if not line:
                    if self.verbose:
                        print(
                            f"Generated an empty line for letter {letter_idx + 1}.{sample_idx + 1}."
                            f" Skipping to next sampling..."
                        )
                    continue

                score = self.score_line(line, curr_best_poem)

                if self.verbose:
                    print(f"L. {letter_idx + 1}.{sample_idx + 1} - {line} ({score}).")

                if score is not None:  # Can be None if the final word of the line is not in the rhyme dictionary
                    all_opts_line.append((line, score))

                # If at least one valid line was generated and we do not have to rhyme, then we do not have to
                # continue sampling so we can break here.
                if all_opts_line and not must_rhyme:
                    break

            if not all_opts_line:
                # TODO: Add a way to handle this case. It can occur when every sample yields "None" for the score,
                # which can happen when the final word of the line is not in the rhyme dictionary.
                # use Phyme? (https://github.com/emo-eth/Phyme/tree/master)

                if self.verbose:
                    print(f"Couldn't generate line {letter_idx + 1}. Aborting...")
                success = False
                break

            # Sort all generated lines by to select the best (first) one, based on:
            # 1. rhyme score (higher better)
            # 2. syllable score (higher better)
            # 3. perplexity (lower better)
            # TODO: harmonic mean
            all_opts_line = sorted(
                all_opts_line, key=lambda x: (x[1].rhyme_score, x[1].syllable_score, -x[1].ppl), reverse=True
            )
            best_line = all_opts_line[0][0]

            # If this is the first line with this rhyme letter, add it to the scheme2words dictionary
            if rhyme_letter not in self.scheme2words or not self.scheme2words[rhyme_letter]:
                last_word = best_line.split()[-1]
                try:
                    rhyming_words = rhymer.get_rhyming_words(last_word)
                except KeyError:
                    if self.verbose:
                        print(
                            f"First rhyme word for letter {rhyme_letter} not found in rhyme dictionary: {last_word}"
                        )
                    success = False
                    break
                else:
                    # Set rhyme for this letter - remove the word itsel
                    try:
                        rhyming_words.remove(last_word)
                    except ValueError:
                        pass
                    self.scheme2words[rhyme_letter] = rhyming_words
                    print(f"Set the rhyming words for letter {rhyme_letter} to {last_word}: {rhyming_words}")

            all_opts_poem.append(all_opts_line)
            curr_best_poem.append(best_line)
            prompt += best_line

            if self.verbose:
                print(f"L. {letter_idx + 1} - Best line: {all_opts_line[0][0]} ({all_opts_line[0][1]})")
                print(f"L. {letter_idx + 1} - Poem so far: {prompt}\n")

        if auto_move_model:
            self.model = self.model.to("cpu")

        final_poem = Poem(
            prompt,
            rhyme_scheme=self.rhyme_scheme,
            rhyme_every=self.rhyme_every,
            success=success,
            candidates=all_opts_poem,
        )

        return final_poem

    def score_line(
        self,
        line: str,
        curr_best_poem: list[str],
        ppl_weight: float = 1.0,
        rhyme_weight: float = 1.0,
        syllable_weight: float = 1.0,
    ) -> LineScore | None:
        """
        Score a line based on perplexity, rhyme, and syllable count. The weights are used to adjust the importance of
        each factor. The perplexity is calculated based on the model, the rhyme is calculated based on the rhyme scheme,
        and the syllable count is calculated based on the number of syllables in the line w.r.t. 'rhyme_every'.

        :param line: the line to score
        :param curr_best_poem: the best lines of the poem so far
        :param ppl_weight: the weight of perplexity
        :param rhyme_weight: the weight of rhyme
        :param syllable_weight: the weight of syllable count
        :return: the score (weighted sum of perplexity, rhyme, and syllable count)
        """
        # Calculate PPL on the current full poem
        poem_text = "".join(curr_best_poem) + line
        ppl = self.calculate_perplexity(poem_text)
        rhyme_score = self.calculate_rhyme_score(line, curr_best_poem)
        syllable_score = self.calculate_syllable_score(line)

        if any(score is None for score in (ppl, rhyme_score, syllable_score)):
            return None

        return LineScore(rhyme_weight * rhyme_score, syllable_weight * syllable_score, ppl_weight * ppl)

    @cached_property
    def default_processing_device(self) -> torch.device:
        """
        Get the default processing device.

        :return: the default processing device
        """
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_processing_device(self, device: DeviceLikeType | None) -> torch.device:
        """
        Get the selected processing device. If None, the default processing device is used (cuda if available,
        else cpu).

        :param device: the device to use
        :return: the processing device
        """
        return self.default_processing_device if device is None else torch.device(device)

    def calculate_perplexity(
        self,
        line,
        device: DeviceLikeType | None = None,
        auto_move_model: bool = True,
        model_kwargs: dict | None = None,
    ) -> float | None:
        """
        Calculate the perplexity of a line based on the model.

        :param line: the line to calculate the perplexity of
        :param device: the device to use. If None, the default processing device is used (cuda if available, else cpu)
        :param auto_move_model: whether to automatically move the model to the device before generating the poem
        and back to cpu after generating the poem. Useful to not needlessly occupy GPU memory.
        :param model_kwargs: additional model kwargs to pass to the model call
        :return: the perplexity or None if it is NaN
        """
        if auto_move_model:
            self.model = self.model.to(self.get_processing_device(device))
        encoded = self.tokenizer(line, return_tensors="pt").to(self.model.device)
        target_ids = encoded.input_ids.clone()
        model_kwargs = model_kwargs or {}

        with torch.inference_mode():
            outputs = self.model(**encoded, labels=target_ids, **model_kwargs)

        if auto_move_model:
            self.model = self.model.to("cpu")

        ppl = torch.exp(outputs.loss).item()

        return None if np.isnan(ppl) else ppl

    def calculate_rhyme_score(self, line: str, curr_best_poem: list[str]) -> float | None:
        """
        Calculate the rhyme score of a line based on the rhyme scheme. It checks whether the last word of the line
        rhymes with the previous lines according to the rhyme scheme.

        :param line: the line to calculate the rhyme score of
        :param curr_best_poem: the best lines of the poem so far
        :return: the rhyme score or None if the word to rhyme with or the current word is not in the rhyme dictionary
        """
        if not self.rhymer.custom_word2rhyme:
            return 0.0

        word2rhyme = self.rhymer.custom_word2rhyme

        curr_line_idx = len(curr_best_poem)
        curr_rhyme_letter = self.rhyme_scheme[curr_line_idx]

        # If this is the first index that has this rhyme letter, return a score 1.0
        if curr_rhyme_letter not in self.rhyme_scheme[:curr_line_idx]:
            return 1.0

        first_rhyme_idx = self.rhyme_scheme.index(curr_rhyme_letter)
        first_line_with_rhyme = curr_best_poem[first_rhyme_idx]

        rhyme_word = first_line_with_rhyme.split()[-1]
        try:
            rhyme = word2rhyme[rhyme_word]
        except KeyError:
            if self.verbose:
                print(f"First rhyme word for letter {curr_rhyme_letter} not found in rhyme dictionary: {rhyme_word}")
            return 0.0

        last_word = line.split()[-1]
        try:
            last_word_rhyme = word2rhyme[last_word]
        except KeyError:
            if self.verbose:
                print(f"Word not found in rhyme dictionary: {last_word}")
            return 0.0

        if rhyme[-1] == last_word_rhyme[-1]:
            # For variability, we prefer if the onset of the last syllable is different between the two words
            if rhyme[0] != last_word_rhyme[0]:
                return 1.0
            else:
                return 0.5
        else:
            return 0.0

    def calculate_syllable_score(self, line: str) -> float:
        """
        Calculate the syllable score of a line based on 'rhyme_every'. If the line has an exact multiple of
        'rhyme_every', it gets full scores. If not, it gets a score based on how close it is to the next multiple. For
        each distance from an exact match, we deduct 0.1. Lowest score is 0.

        :param line: the line to calculate the syllable score of
        :return: the syllable score
        """
        num_syllables = naive_count_syllables(line)[1]
        return max(0.0, 1.0 - abs(self.rhyme_every - (num_syllables % self.rhyme_every) / 10))


if __name__ == "__main__":
    rhymer = Rhymer(
        f_word2rhyme=r"/home/local/vanroy/poetry-generation/data/rhymeDictionary_en.pickle",
        f_rhyme2word=r"/home/local/vanroy/poetry-generation/data/rhymeDictionary_inv_en.pickle",
    )
    poet = Poet(
        model_name="gpt2",
        rhymer=rhymer,
        rhyme_every=8,
        rhyme_scheme="AABB",
        num_samples=1,
        verbose=True,
    )
    poem = poet.generate_poem("I like to eat these apples.")
    print(poem)
