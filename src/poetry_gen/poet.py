import pickle
from dataclasses import dataclass, field
from functools import cached_property
from os import PathLike
from pathlib import Path

import torch
from poetry_gen.rhyme import RhymeLineStopper, RhymeLogitsProcessor
from poetry_gen.utils import count_syllables
from torch._prims_common import DeviceLikeType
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
    model_name: str
    f_word2rhyme: str | PathLike
    f_rhyme2word: str | PathLike
    rhyme_every: int = 7
    rhyme_scheme: str = "AABB"
    num_samples: int = 5
    word2rhyme: dict[str, tuple[str, ...]] = field(init=False)
    rhyme2word: dict[str, list[str]] = field(init=False)
    model: PreTrainedModel = field(init=False)
    tokenizer: PreTrainedTokenizer = field(init=False)

    def __post_init__(self):
        self.word2rhyme = pickle.loads(Path(self.f_word2rhyme).read_bytes())
        self.rhyme2word = pickle.loads(Path(self.f_rhyme2word).read_bytes())

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def generate_poem(self, prompt, device: DeviceLikeType | None = None, auto_move_model: bool = True):
        """
        Generate a poem from a prompt. The way to do this is to generate line by line in a poem and score each generated
        line. Then, we can use the scores to select the best line for each position in the poem, or select the best
        scoring line and continue from there. This is similar to beam search. Scores are assigned based on whether
        a line rhymes correctly according to the rhyme scheme, whether it has the correct number of syllables, and
        whether it has a good score according to the model. The number of lines to generate is determined by the rhyme
        scheme, e.g. AABB means 4 lines.

        :param prompt: initial text that serves as a prompt
        :return: the poem
        """
        if auto_move_model:
            self.model.to(self.get_processing_device(device))

        all_opts_poem = []
        curr_best_poem = []
        for letter_idx, rhyme_letter in enumerate(self.rhyme_scheme):
            all_opts_line = []
            for i in range(self.num_samples):
                # Keeps state so must be reset for every attempt
                logits_processor = RhymeLogitsProcessor(
                    tokenizer=self.tokenizer,
                    f_word2rhyme=self.f_word2rhyme,
                    f_rhyme2word=self.f_rhyme2word,
                    rhyme_every=self.rhyme_every,
                    rhyme_scheme=self.rhyme_scheme,
                )
                rhyme_stopper = RhymeLineStopper(self.tokenizer, self.rhyme_every, letter_idx)

                encoded = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                with torch.inference_mode():
                    generated = self.model.generate(
                        **encoded,
                        logits_processor=LogitsProcessorList([logits_processor]),
                        stopping_criteria=StoppingCriteriaList([rhyme_stopper]),
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                line = self.tokenizer.decode(generated[0], skip_special_tokens=True)
                score = self.score_line(line, curr_best_poem)
                if score is not None:  # Can be None if the final word of the line is not in the rhyme dictionary
                    all_opts_line.append((line, score))

            all_opts_line = sorted(all_opts_line, key=lambda x: x[1], reverse=True)
            all_opts_poem.append(all_opts_line)
            curr_best_poem.append(all_opts_line[0][0])
            prompt += all_opts_line[0][0]
            print(all_opts_poem)
            print(prompt)

        if auto_move_model:
            self.model.to("cpu")

        return curr_best_poem

    def score_line(
        self, line, curr_best_poem, ppl_weight=1.0, rhyme_weight=1.0, syllable_weight=1.0
    ) -> tuple[float, float, float] | None:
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
        ppl = self.calculate_perplexity(line)
        rhyme_score = self.calculate_rhyme_score(line, curr_best_poem)
        syllable_score = self.calculate_syllable_score(line)

        if any(score is None for score in (ppl, rhyme_score, syllable_score)):
            return None

        return rhyme_weight * rhyme_score, syllable_weight * syllable_score, ppl_weight * ppl

    @cached_property
    def default_processing_device(self) -> torch.device:
        """
        Get the default processing device.

        :return: the default processing device
        """
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_processing_device(self, device: DeviceLikeType | None) -> torch.device:
        """
        Get the processing device.

        :param device: the device to use
        :return: the processing device
        """
        if device is None:
            return self.default_processing_device
        return torch.device(device)

    def calculate_perplexity(self, line, device: DeviceLikeType | None = None, auto_move_model: bool = True) -> float:
        """
        Calculate the perplexity of a line based on the model.

        :param line: the line to calculate the perplexity of
        :param device: the device to use. If None, the default processing device is used (cuda if available, else cpu)
        :param auto_move_model: whether to automatically move the model to the device
        :return: the perplexity
        """
        if auto_move_model:
            self.model.to(self.get_processing_device(device))
        encoded = self.tokenizer(line, return_tensors="pt").to(self.model.device)
        target_ids = encoded.input_ids.clone()

        with torch.inference_mode():
            outputs = self.model(**encoded, labels=target_ids)

        if auto_move_model:
            self.model.to("cpu")

        ppl = torch.exp(outputs.loss).item()

        return ppl

    def calculate_rhyme_score(self, line: str, curr_best_poem: list[str]) -> float | None:
        """
        Calculate the rhyme score of a line based on the rhyme scheme. It checks whether the last word of the line
        rhymes with the previous lines according to the rhyme scheme.

        :param line: the line to calculate the rhyme score of
        :param curr_best_poem: the best lines of the poem so far
        :return: the rhyme score
        """
        curr_line_idx = len(curr_best_poem)
        curr_rhyme_letter = self.rhyme_scheme[curr_line_idx]

        # If this is the first index that has this rhyme letter, return a score 1.0
        if curr_rhyme_letter not in self.rhyme_scheme[:curr_line_idx]:
            return 1.0

        first_rhyme_idx = self.rhyme_scheme.index(curr_rhyme_letter)
        first_line_with_rhyme = curr_best_poem[first_rhyme_idx]

        try:
            rhyme_word = first_line_with_rhyme.split()[-1]
            rhyme = self.word2rhyme[rhyme_word]
            last_word = line.split()[-1]
            last_word_rhyme = self.word2rhyme[last_word]
        except KeyError:
            return None

        if rhyme[-1] == last_word_rhyme[-1]:
            if rhyme[0] != last_word_rhyme[0]:
                return 1.0
            else:
                return 0.5
        elif rhyme in last_word_rhyme:
            if rhyme[0] != last_word_rhyme[0]:
                return 0.75
            else:
                return 0.25
        else:
            return 0.0

    def calculate_syllable_score(self, line: str) -> float:
        """
        Calculate the syllable score of a line based on 'rhyme_every'. If the line has an exact multiple of
        'rhyme_every', it gets full scores. If not, it gets a score based on how close it is to the next multiple.

        :param line: the line to calculate the syllable score of
        :return: the syllable score
        """
        num_syllables = count_syllables(line)[0]
        return max(0.0, 1.0 - abs(self.rhyme_every - (num_syllables % self.rhyme_every) / 10))


if __name__ == "__main__":
    poet = Poet(
        model_name="gpt2",
        f_word2rhyme=r"F:\python\poetry-generation\data\rhymeDictionary_en.pickle",
        f_rhyme2word=r"F:\python\poetry-generation\data\rhymeDictionary_inv_en.pickle",
        rhyme_every=7,
        rhyme_scheme="AABB",
        num_samples=10,
    )
    poem = poet.generate_poem("I like to eat apples")
    print(poem)
