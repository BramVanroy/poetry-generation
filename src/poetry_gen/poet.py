import functools
import random
import string
from dataclasses import dataclass, field
from os import PathLike

import numpy as np
import torch
import torch.nn.functional as F
from poetry_gen.linescore import LineScore
from poetry_gen.poem import Poem
from poetry_gen.processors.no_start_punct_logits import NoStartPunctLogits
from poetry_gen.processors.prior_logits import InfusePriorLogits
from poetry_gen.processors.syll_count_stop import MaxSyllLineStopper
from poetry_gen.rhymer import Rhymer
from poetry_gen.utils import naive_count_syllables, PromptLengthClassification
from tqdm import trange
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizer,
    StoppingCriteriaList,
)


def auto_batch_size_reduction(method):
    """
    Custom decorator that will try to reduce the batch size if an OutOfMemoryError is raised in CUDA. If the
    batch size is already 1, it will raise a ValueError. If auto_batch_size_reduction is False, it will not reduce the
    batch size and will instead immediately raise the OutOfMemoryError.
    """

    @functools.wraps(method)
    def wrapper(self: "Poet", *args, **kwargs):
        if self.auto_reduce_batch_size:
            while True:
                try:
                    return method(self, *args, **kwargs)
                except torch.cuda.OutOfMemoryError as exc:
                    if self.batch_size == 1:
                        raise ValueError(
                            "OutOfMemoryError triggered but batch_size is already 1 so cannot go lower."
                        ) from exc

                    self.batch_size = max(self.batch_size // 2, 1)
                    if self.verbose:
                        print(
                            f"Caught torch.cuda.OutOfMemoryError, dividing batch size by two ({self.batch_size})"
                            f" and retrying..."
                        )
                    # Clear the current CUDA memory to prevent accumulation of unused memory.
                    torch.cuda.empty_cache()
        else:
            return method(self, *args, **kwargs)

    return wrapper


@dataclass
class Poet:
    """
    `Poet` class that can generate poems based on a given prompt. It generates lines based on a given model and
    tokenizer, and scores them based on the rhyme scheme, syllable count, and perplexity. It can generate multiple
    candidates for each line and select the best one based on the scores. It can also try to avoid repeating the same
    rhyme word for a letter.

    :param model_name: the model name to use
    :param rhymer: the rhymer object to use, which contains word-level information about rhymes
    :param rhyme_every: the number of syllables after which a rhyme should occur
    :param rhyme_scheme: the rhyme scheme to use, in the form of letters, e.g. "AABB"
    :param num_candidates: the number of candidates to generate for each line. Higher values take more time but
    increase the chance of finding a good line.
    :param batch_size: the initial batch size to use for generation and perplexity calculations. This will automatically
    be reduced (divided by two) if 'auto_reduce_batch_size is enabled and an OutOfMemoryError is raised in CUDA.
    :param all_rhmyme_candidates: whether to consider all the rhyme candidates that the Rhymer suggests for a given
    word, or only pick a random selection. Picking a random candidate is faster but will likely lead to worse results.
    :param device_map: the device (map) to use for the model. If 'auto', it will automatically use all available GPUs.
    :param use_torch_compile: whether to use torch.compile to compile the model. This can speed up the model but is not
    supported on all platforms and models.
    :param auto_reduce_batch_size: whether to automatically reduce the batch size if an OutOfMemoryError is raised in
    CUDA. If False, it will immediately raise the error.
    :param verbose: whether to print progress information
    """

    model_name: str
    rhymer: Rhymer
    rhyme_every: int | list[int] = 7
    rhyme_scheme: str = "AABB"
    num_candidates: int = 5
    batch_size: int = 4
    nmf_file: str | PathLike | None = None
    all_rhmyme_candidates: bool = False
    device_map: str | dict | None = None
    use_torch_compile: bool = False
    auto_reduce_batch_size: bool = True
    verbose: bool = False
    model_init_kwargs: dict = field(default_factory=dict)
    tokenizer_init_kwargs: dict = field(default_factory=dict)
    model: PreTrainedModel = field(init=False)
    tokenizer: PreTrainedTokenizer = field(init=False)
    scheme2words: dict[str, list[str]] = field(init=False)
    rhyme_every_current: int = field(init=False)

    def __post_init__(self):
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, device_map=self.device_map, **self.model_init_kwargs
        )
        self.model.eval()
        if self.use_torch_compile:
            try:
                self.model = torch.compile(self.model)  # noqa
                if self.verbose:
                    print("Compiled the model with torch.compile!")
            except RuntimeError:  # Not supported on Windows
                if self.verbose:
                    print("torch.compile not supported. Skipping...")
                pass

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **self.tokenizer_init_kwargs)
        if not self.tokenizer.pad_token_id:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.scheme2words = {letter: [] for letter in self.rhyme_scheme}
        self._initial_batch_size = self.batch_size

        self.rhyme_every = self.rhyme_every if isinstance(self.rhyme_every, list) else [self.rhyme_every] * len(self.rhyme_scheme)
        self.rhyme_every_current = self.rhyme_every[0]
        if len(self.rhyme_every) != len(self.rhyme_scheme):
            raise ValueError(
                f"'rhyme_every' must be an int or a list with a length equal to the length of 'rhyme_scheme' "
                f"({len(self.rhyme_scheme)})."
            )

    @torch.inference_mode()
    @auto_batch_size_reduction
    def _generate_line_candidates(
        self, prompt: str, topic: str | None = None, only_return_generation: bool = True, syll_len: int | None = None, **gen_kwargs
    ) -> list[str]:
        """
        Generate a line from a prompt.

        :param prompt: initial text that serves as a prompt
        :param only_return_generation: whether to only return the generations
        :param gen_kwargs: keyword argyments to pass to the generate call
        :return: the generated line
        """
        rhyme_every = syll_len or self.rhyme_every_current
        prompt_batched = [prompt] * self.num_candidates
        lines = []

        prior_processor = None
        if topic:
            if not self.nmf_file:
                raise ValueError("If a topic is provided, an NMF file must be provided in initialization as well.")
            else:
                prior_processor = InfusePriorLogits.from_nmf(
                    self.nmf_file,
                    tokenizer_or_name=self.tokenizer,
                    topic=topic,
                    # TODO: entropy_threshold=xxx,
                    verbose=False,
                )

                if self.verbose:
                    print(f"Infusing topic '{topic}' into the generation process...")

        for batch_idx in trange(
            0, len(prompt_batched), self.batch_size, disable=not self.verbose, desc="Generating lines", leave=False
        ):
            batch = prompt_batched[batch_idx : batch_idx + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt").to(self.model.device)

            rhyme_stopper = MaxSyllLineStopper(
                tokenizer=self.tokenizer,
                prompt_length=encoded.input_ids.shape[-1],
                rhyme_every=rhyme_every,
            )
            rhyme_constraints = NoStartPunctLogits(
                tokenizer=self.tokenizer,
                prompt_length=encoded.input_ids.shape[-1],
            )

            processor_list = LogitsProcessorList(
                [prior_processor, rhyme_constraints] if prior_processor is not None else [rhyme_constraints]
            )
            generated = self.model.generate(
                **encoded,
                stopping_criteria=StoppingCriteriaList([rhyme_stopper]),
                logits_processor=processor_list,
                pad_token_id=self.tokenizer.eos_token_id,
                **gen_kwargs,
            )
            if only_return_generation:
                generated_tokens = generated[:, encoded.input_ids.shape[-1] :]
            else:
                generated_tokens = generated
            lines += self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        return lines

    def _add_rhyme_candidates(self, line: str, rhyme_word_candidates: list[str]) -> list[str]:
        """
        Add rhyme candidates to the line.

        :param line: the line to add rhyme candidates to
        :param rhyme_word_candidates: the rhyme word candidates
        :return: the line with rhyme candidates
        """
        line_no_cand = line
        lines = []
        if not self.all_rhmyme_candidates:
            rhyme_word_candidates = [random.choice(rhyme_word_candidates)]

        for selected_cand in rhyme_word_candidates:
            line = line_no_cand + f" {selected_cand}"
            num_syllables = naive_count_syllables(line)[1]

            while num_syllables > self.rhyme_every_current and line_no_cand:
                line_no_cand = " ".join(line_no_cand.split()[:-1])
                line = line_no_cand + f" {selected_cand}"
                num_syllables = naive_count_syllables(line)[1]

            lines.append(line)

        return lines

    def _verify_init_prompt(self, prompt: str) -> int:
        """
        Verify the initial prompt by making sure it is not longer than 'rhyme_every'. It returns whether the prompt
        has the perfect size or not (same number of syllables as 'rhyme_every'). This can then be used to determine
        whether the line should be completed or that we can start generating the next line.

        :param prompt: the prompt to verify
        :return: whether the prompt has the perfect size or not
        """
        num_syllables = naive_count_syllables(prompt)[1]
        if num_syllables > self.rhyme_every_current:
            raise ValueError(
                f"Prompt is longer ({num_syllables}) than current 'rhyme_every' ({self.rhyme_every_current}), which is"
                f" not allowed. 'prompt' input must be equal to or shorter than 'rhyme_every'."
            )
        else:
            return self.rhyme_every_current - num_syllables

    @staticmethod
    def _line_postprocessing(line: str) -> str:
        """
        Postprocess a line after generation.

        :param line: the line to postprocess
        :return: the postprocessed line
        """
        line = " ".join(line.split())
        return line

    def generate_poem(
        self,
        prompt: str,
        topic: str | None = None,
        avoid_same_rhyme_repetition: bool = True,
        **gen_kwargs,
    ) -> Poem:
        """
        Generate a poem from a prompt. The way to do this is to generate line by line in a poem and score each generated
        line. Then, we can use the scores to select the best line for each position in the poem, or select the best
        scoring line and continue from there. This is similar to beam search. Scores are assigned based on whether
        a line rhymes correctly according to the rhyme scheme, whether it has the correct number of syllables, and
        whether it has a good score according to the model. The number of lines to generate is determined by the rhyme
        scheme, e.g. AABB means 4 lines.

        :param prompt: initial text that serves as a prompt
        :param avoid_same_rhyme_repetition: whether to try to avoid repeating the same rhyme word for a letter
        :param gen_kwargs: additional model kwargs to pass to the model `.generate` call. Will add
        'max_new_tokens=50' by default.
        :return: the poem
        """
        gen_kwargs["max_new_tokens"] = gen_kwargs.get("max_new_tokens", 50)

        fill_up_prompt_len = self._verify_init_prompt(prompt)

        all_opts_poem = []
        curr_best_poem = []
        success = True
        for letter_idx, rhyme_letter in enumerate(self.rhyme_scheme):
            self.rhyme_every_current = self.rhyme_every[letter_idx]
            # If this is the second time a rhyming letter of the schema occurs, we already have rhyming candidates
            must_rhyme = rhyme_letter in self.scheme2words and self.scheme2words[rhyme_letter]
            rhyme_word_candidates = self.scheme2words[rhyme_letter] if must_rhyme else None

            if letter_idx == 0:
                # The prompt is not complete yet
                if fill_up_prompt_len > 0:
                    # The initial prompt is not complete yet - still generate `fill_up_prompt_len` syllables
                    lines = self._generate_line_candidates(
                        prompt, topic=topic, only_return_generation=False, syll_len=fill_up_prompt_len,
                        **gen_kwargs
                    )
                else:
                    lines = [prompt]
            else:
                lines = self._generate_line_candidates(
                    prompt, topic=topic, only_return_generation=True,
                    **gen_kwargs
                )

            lines = [lstrip for line in lines if (lstrip := line.strip())]
            lines = [self._line_postprocessing(line) for line in lines]

            if rhyme_word_candidates:
                if self.verbose:
                    print("Adding rhyme candidates...")
                # Replace the final xx words to plug in the rhyme candidates. All rhyme candidates will be added
                # in "suitable places"
                lines = [
                    added_line
                    for line in lines
                    for added_line in self._add_rhyme_candidates(line, rhyme_word_candidates)
                ]

                if self.verbose:
                    print("Done adding rhyme candidates!")

            scores = self.score_lines(lines, curr_best_poem)
            if self.verbose:
                all_opts_line = []
                for sample_idx, (line, score) in enumerate(zip(lines, scores), 1):
                    if self.verbose:
                        print(f"L. {letter_idx + 1}.{sample_idx + 1} - {line} ({score}).")

                    if score is not None:  # Can be None if one of the scores is None
                        all_opts_line.append((line, score))
            else:
                # Faster (we do not need the constant .append, and do not need the for loop for printing the progress)
                all_opts_line = [(line, score) for line, score in zip(lines, scores)]

            if not all_opts_line:
                if self.verbose:
                    print(f"Couldn't generate line {letter_idx + 1}. Aborting...")
                success = False
                break

            # Calculate normalized values across all candidates, get their score, and sort them
            all_opts_line = LineScore.norm_score_sort(all_opts_line)

            best_line = None
            best_score = None
            if self.verbose:
                print("Finding line with a rhyming word in the rhyme dictionary...")

            # Loop over the sorted lines to find the first one that has a rhyming word in the rhyme dictionary
            for tmp_best_line, tmp_score in all_opts_line:
                best_line = tmp_best_line
                best_score = tmp_score
                if rhyme_letter not in self.scheme2words or not self.scheme2words[rhyme_letter]:
                    try:
                        last_word = tmp_best_line.split()[-1].strip(string.punctuation)
                        rhyming_words = rhymer.get_rhyming_words(last_word)
                    except KeyError:
                        # If the best line's final word is not in the rhyme dictionary,
                        # move up to the next best line until we find something that does
                        continue
                    else:
                        # Set rhyme for this letter - remove the word itself
                        try:
                            rhyming_words.remove(last_word)
                        except ValueError:
                            pass
                        self.scheme2words[rhyme_letter] = rhyming_words
                        print(f"Set the rhyming words for letter {rhyme_letter} to {last_word}: {rhyming_words}")
                        break
                else:
                    # Don't need to loop further than the best line (first one) if we know what to rhyme on
                    if avoid_same_rhyme_repetition:
                        # Try to remove the current last word so that we don't rhyme on the same word again
                        # but only if there are enough other options left
                        last_word = best_line.split()[-1].strip(string.punctuation)
                        num_rhymes_left = self.rhyme_scheme[letter_idx + 1 :].count(rhyme_letter)
                        try:
                            # This does not always work because
                            if len(self.scheme2words[rhyme_letter]) > num_rhymes_left:
                                self.scheme2words[rhyme_letter].remove(last_word)
                        except ValueError:
                            pass

                    break

            all_opts_poem.append(all_opts_line)
            curr_best_poem.append(best_line)
            prompt += best_line

            if self.verbose:
                print(f"L. {letter_idx + 1} - Best line: {best_line} ({best_score})")
                print(f"L. {letter_idx + 1} - Poem so far (w/o <line>): {'<line>'.join(curr_best_poem)}\n")

        final_poem = Poem(
            prompt,
            rhyme_scheme=self.rhyme_scheme,
            rhyme_every=self.rhyme_every,
            success=success,
            best_lines=curr_best_poem,
            candidates=all_opts_poem,
        )

        # Reset batch size
        self.batch_size = self._initial_batch_size
        return final_poem

    def score_lines(
        self,
        lines: list[str],
        curr_best_poem: list[str],
    ) -> list[LineScore | None]:
        """
        Score a batch of lines based on perplexity of the poem so far and the individual line, rhyme, and
        syllable count.

        :param lines: the lines to score
        :param curr_best_poem: the best lines of the poem so far
        :return: the scores
        """
        if self.verbose:
            print("Scoring lines...")
        poem_texts = ["".join(curr_best_poem) + line for line in lines]

        line_ppls = self.calculate_perplexity(lines)
        poem_ppls = self.calculate_perplexity(poem_texts)

        rhyme_scores = [self.calculate_rhyme_score(line, curr_best_poem) for line in lines]
        syllable_scores = [self.calculate_syllable_score(line) for line in lines]

        scores = [
            (
                None
                if any(score is None for score in (rhyme_score, syllable_score, poem_ppl, line_ppl))
                else LineScore(
                    rhyme_score=rhyme_score, syllable_score=syllable_score, ppl_poem=poem_ppl, ppl_line=line_ppl
                )
            )
            for rhyme_score, syllable_score, poem_ppl, line_ppl in zip(
                rhyme_scores, syllable_scores, poem_ppls, line_ppls
            )
        ]
        if self.verbose:
            print("Done scoring lines!")

        return scores

    @torch.inference_mode()
    @auto_batch_size_reduction
    def calculate_perplexity(
        self,
        lines: list[str],
        **model_kwargs,
    ) -> list[float | None]:
        """
        Calculate the perplexity of a line based on the model.

        :param lines: batch of lines to calculate the perplexity of
        :param model_kwargs: additional model kwargs to pass to the model call
        :return: the perplexity or None if it is NaN
        """
        ppls = []
        for batch_idx in trange(
            0, len(lines), self.batch_size, disable=not self.verbose, desc="Calculating perplexities", leave=False
        ):
            batch = lines[batch_idx : batch_idx + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True).to(self.model.device)
            target_ids = encoded.input_ids.clone()
            outputs = self.model(**encoded, labels=target_ids, **model_kwargs)
            batch_logits = outputs.logits.detach()
            batch_labels = encoded.input_ids

            for logits, labels in zip(batch_logits, batch_labels):
                # Shift so that tokens < n predict n
                shift_logits = logits[:-1, :].contiguous()
                shift_labels = labels[1:].contiguous()

                loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                ppl = torch.exp(loss).item()
                ppls.append(None if np.isnan(ppl) else ppl)

        return ppls

    def calculate_rhyme_score(self, line: str, curr_best_poem: list[str]) -> float | None:
        """
        Calculate the rhyme score of a line based on the rhyme scheme. It checks whether the last word of the line
        rhymes with the previous lines according to the rhyme scheme. If this is the first line of the rhyming scheme,
        the score will be the number of rhyming words that can be found for it.

        :param line: the line to calculate the rhyme score of
        :param curr_best_poem: the best lines of the poem so far
        :return: the rhyme score or None if the word to rhyme with or the current word is not in the rhyme dictionary
        """
        curr_line_idx = len(curr_best_poem)
        curr_rhyme_letter = self.rhyme_scheme[curr_line_idx]
        last_word = line.split()[-1].strip(string.punctuation)
        rhyming_words = set(self.rhymer.get_rhyming_words(last_word))

        if curr_rhyme_letter in self.scheme2words:
            return len(rhyming_words)
        else:
            if last_word in self.scheme2words[curr_rhyme_letter]:
                return 1.0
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
        return max(0.0, 1.0 - abs(self.rhyme_every_current - (num_syllables % self.rhyme_every_current) / 10))


if __name__ == "__main__":
    poems = []
    for _ in range(1):
        rhymer = Rhymer(
            f_word2rhyme=r"/home/local/vanroy/poetry-generation/data/rhymeDictionary_en.pickle",
            f_rhyme2word=r"/home/local/vanroy/poetry-generation/data/rhymeDictionary_inv_en.pickle",
        )
        poet = Poet(
            model_name="gpt2",
            device_map="auto",
            rhymer=rhymer,
            nmf_file="/home/local/vanroy/poetry-generation/data/nmf_en_d100_vocab.pickle",
            rhyme_every=[5, 7, 5],
            rhyme_scheme="ABC",
            num_candidates=1024,
            use_torch_compile=False,
            verbose=True,
            batch_size=16,
        )
        poem = poet.generate_poem(
            "The winds blow",
            topic="season",
            do_sample=True,
            top_k=15,
            temperature=0.4,
            repetition_penalty=3.0,
            no_repeat_ngram_size=1,
        )
        poems.append(poem)

    for poem in poems:
        print("Final poem:\n===========\n", "\n".join(poem.best_lines))

        """ # BUG: first given line is not considered for the rhyming scheme
        I like to eat these apples.
        Now, I'm not sure if it's
        just my apple eating habits,
        or if it's just that I'm
        eating them all the time.
        """
