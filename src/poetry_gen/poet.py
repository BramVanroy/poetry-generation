import re
from dataclasses import dataclass, field
from os import PathLike

import torch
from tqdm import trange
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizer,
    StoppingCriteriaList,
)

from poetry_gen.metrics.combine_metrics import MetricCombinator
from poetry_gen.poem import Poem
from poetry_gen.processors.no_start_punct_logits import NoStartPunctLogits
from poetry_gen.processors.prior_logits import InfusePriorLogits
from poetry_gen.processors.syll_count_stop import MaxSyllLineStopper
from poetry_gen.rhymer import Rhymer
from poetry_gen.utils import auto_batch_size_reduction, naive_count_syllables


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

    model_or_model_name: str | PreTrainedModel
    rhymer: Rhymer
    combined_metrics: MetricCombinator
    tokenizer: PreTrainedTokenizer = None
    line_lengths: int | list[int] = 7
    rhyme_scheme: str = "AABB"
    num_candidates: int = 5
    batch_size: int = 4
    nmf_file: str | PathLike | None = None
    max_rhmyme_candidates: int = 1
    device_map: str | dict | None = None
    use_torch_compile: bool = False
    auto_reduce_batch_size: bool = True
    verbose: bool = False
    model_init_kwargs: dict = field(default_factory=dict)
    tokenizer_init_kwargs: dict = field(default_factory=dict)
    model: PreTrainedModel = field(init=False)
    scheme2words: dict[str, set[str]] = field(init=False)
    chosen_rhyme_words: dict[str, set[str]] = field(init=False)
    curr_line_len_goal: int = field(init=False)

    def __post_init__(self):
        if getattr(self.combined_metrics, "score_aggregator", None) is None:
            raise ValueError(
                "The 'combined_metrics' object must have a 'score_aggregator' attribute when working with Poet."
            )

        if isinstance(self.model_or_model_name, str):
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map=self.device_map, **self.model_init_kwargs
            )
        elif isinstance(self.model_or_model_name, PreTrainedModel):
            self.model = self.model_or_model_name
        else:
            raise ValueError("'model_or_model_name' must be a string or a PreTrainedModel instance.")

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
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model.config._name_or_path, **self.tokenizer_init_kwargs
            )
        if not self.tokenizer.pad_token_id:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.scheme2words = {letter: set() for letter in self.rhyme_scheme}
        self.chosen_rhyme_words = {letter: set() for letter in self.rhyme_scheme}
        self._initial_batch_size = self.batch_size

        self.line_lengths = (
            self.line_lengths if isinstance(self.line_lengths, list) else [self.line_lengths] * len(self.rhyme_scheme)
        )
        self.curr_line_len_goal = self.line_lengths[0]
        if len(self.line_lengths) != len(self.rhyme_scheme):
            raise ValueError(
                f"'line_lengths' must be an int or a list with a length equal to the length of 'rhyme_scheme' "
                f"({len(self.line_lengths)})."
            )

    @torch.inference_mode()
    @auto_batch_size_reduction
    def _generate_line_candidates(
        self,
        prompt: str,
        topic: str | None = None,
        only_return_generation: bool = True,
        syll_len: int | None = None,
        **gen_kwargs,
    ) -> list[str]:
        """
        Generate a line from a prompt.

        :param prompt: initial text that serves as a prompt
        :param only_return_generation: whether to only return the generations
        :param gen_kwargs: keyword argyments to pass to the generate call
        :return: the generated line
        """
        line_len_goal = syll_len or self.curr_line_len_goal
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

        for batch_idx in trange(
            0, len(prompt_batched), self.batch_size, disable=not self.verbose, desc="Generating lines", leave=False
        ):
            batch = prompt_batched[batch_idx : batch_idx + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt").to(self.model.device)

            line_stopper = MaxSyllLineStopper(
                tokenizer=self.tokenizer,
                prompt_length=encoded.input_ids.shape[-1],
                line_len_goal=line_len_goal,
            )
            no_punctstart_constraint = NoStartPunctLogits(
                tokenizer=self.tokenizer,
                prompt_length=encoded.input_ids.shape[-1],
            )

            processor_list = LogitsProcessorList(
                [prior_processor, no_punctstart_constraint]
                if prior_processor is not None
                else [no_punctstart_constraint]
            )
            generated = self.model.generate(
                **encoded,
                stopping_criteria=StoppingCriteriaList([line_stopper]),
                logits_processor=processor_list,
                pad_token_id=self.tokenizer.eos_token_id,
                **gen_kwargs,
            )
            if only_return_generation:
                generated_tokens = generated[:, encoded.input_ids.shape[-1] :]
            else:
                generated_tokens = generated
            lines += self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        lines = list({line.strip() for line in lines})
        return lines

    def _sort_rhyme_words_by_fertility(self, rhyme_words: list[str] | set[str]) -> list[str]:
        """
        Sort the rhyme words by fertility, which is the number of subword tokens needed to encode the word. The fewer
        subword tokens needed, the more frequent the word is assumed to be.

        :param rhyme_words: the rhyme words to sort
        :return: the sorted rhyme words
        """
        rhyme_words = list(set(rhyme_words))
        tokenized = self.tokenizer(rhyme_words)
        # one word with five characters encoded as five subword tokens: 5 / 5 = 1 = bad
        # one word with five characters encoded as one subword token: 1 / 5 = 0.2 = good
        # one word with ten characters encoded as one subword token: 1 / 10 = 0.1 = better
        # smaller is better, although this will bias towards longer words
        word_fertility = [
            (word, len(token_ids) / len(word)) for word, token_ids in zip(rhyme_words, tokenized["input_ids"])
        ]
        word_fertility = sorted(word_fertility, key=lambda x: x[1])

        return [word for word, _ in word_fertility]

    def _add_rhyme_candidates_to_line(self, line: str, rhyme_word_candidates: list[str]) -> list[str]:
        """
        Add rhyme candidates to the line.

        :param line: the line to add rhyme candidates to
        :param rhyme_word_candidates: the rhyme word candidates
        :return: the line with rhyme candidates
        """
        if self.verbose:
            print(f"Adding rhyme candidates to line '{line}'...")
        line_no_cand = line
        lines = []
        rhyme_word_candidates = self._sort_rhyme_words_by_fertility(rhyme_word_candidates)
        max_rhmyme_candidates = min(self.max_rhmyme_candidates, len(rhyme_word_candidates))
        rhyme_word_candidates = rhyme_word_candidates[:max_rhmyme_candidates]

        for selected_cand in rhyme_word_candidates:
            line = line_no_cand + f" {selected_cand}"
            num_syllables = naive_count_syllables(line)[1]

            while num_syllables > self.curr_line_len_goal and line_no_cand:
                line_no_cand = " ".join(line_no_cand.split()[:-1])
                line = line_no_cand + f" {selected_cand}"
                num_syllables = naive_count_syllables(line)[1]

            lines.append(line)

        if self.verbose:
            print(f"Finished adding rhyme candidates to line '{line}'!")
        return lines

    def _verify_init_prompt(self, prompt: str) -> int:
        """
        Verify the initial prompt by making sure it is not longer than 'line_lengths'. It returns whether the prompt
        has the perfect size or not (same number of syllables as 'line_lengths'). This can then be used to determine
        whether the line should be completed or that we can start generating the next line.

        :param prompt: the prompt to verify
        :return: whether the prompt has the perfect size or not
        """
        num_syllables = naive_count_syllables(prompt)[1]
        if num_syllables > self.curr_line_len_goal:
            raise ValueError(
                f"Prompt is longer ({num_syllables}) than current 'line_lengths' ({self.curr_line_len_goal}), which is"
                f" not allowed. 'prompt' input must be equal to or shorter than 'line_lengths'."
            )
        else:
            return self.curr_line_len_goal - num_syllables

    def choose_best_line(self, line_candidates: list[str], line_idx: str, past_lines: list[str] | None) -> str:
        if self.verbose:
            print(f"Choosing best line for line {line_idx}...")
        rhyme_letter = self.rhyme_scheme[line_idx]
        rhyme_words = self.scheme2words[rhyme_letter]

        # Prefer to use words that have not been used yet -- though if this would lead to an empty list, we can re-use words
        filtered_rhyme_words = [word for word in rhyme_words if word not in self.chosen_rhyme_words[rhyme_letter]]

        if filtered_rhyme_words:
            line_candidates = [
                rhyming_line
                for line in line_candidates
                for rhyming_line in self._add_rhyme_candidates_to_line(line, filtered_rhyme_words)
            ]
        elif rhyme_words:
            line_candidates = [
                rhyming_line
                for line in line_candidates
                for rhyming_line in self._add_rhyme_candidates_to_line(line, rhyme_words)
            ]

        scores = self.combined_metrics.batch_score(line_candidates, past_lines=past_lines)

        cand_scores = zip(line_candidates, scores)
        cand_scores = sorted(cand_scores, key=lambda x: x[1], reverse=True)
        best_line = cand_scores[0][0]

        if not self.scheme2words[rhyme_letter]:
            rhyme_words = self.rhymer.get_rhyming_words(best_line.split()[-1].strip().lower())
            self.scheme2words[rhyme_letter] = set(rhyme_words)

        self.chosen_rhyme_words[rhyme_letter].add(best_line.split()[-1].strip().lower())

        if self.verbose:
            print(f"Finished choosing best line for line {line_idx}: '{best_line}'!")
        return best_line

    def generate_poem(
        self,
        prompt: str,
        topic: str | None = None,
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
        'max_new_tokens=50' by default for each line.
        :return: the poem
        """
        gen_kwargs["max_new_tokens"] = gen_kwargs.get("max_new_tokens", 50)

        # Complete the first line
        if self.verbose:
            print("Completing the first line...")
        fill_up_prompt_len = self._verify_init_prompt(prompt)
        first_line_cands = self._generate_line_candidates(
            prompt, topic=topic, syll_len=fill_up_prompt_len, only_return_generation=False, **gen_kwargs
        )
        first_line = self.choose_best_line(first_line_cands, 0, None)
        if self.verbose:
            print("Finished completing the first line!")

        best_lines = [first_line]

        for line_idx in range(1, len(self.rhyme_scheme)):
            if self.verbose:
                print(f"Generating line {line_idx}...")
            self.curr_line_len_goal = self.line_lengths[line_idx]
            past_lines = best_lines[:line_idx]
            poem_so_far = re.sub(r"\s+", " ", " ".join(best_lines))
            line_cands = self._generate_line_candidates(poem_so_far, topic=topic, **gen_kwargs)
            best_line = self.choose_best_line(line_cands, line_idx, past_lines)
            best_lines.append(best_line)
            if self.verbose:
                print(f"Finished generating line {line_idx}!")

        best_lines = [re.sub(r"\s+", " ", line) for line in best_lines]
        poem_so_far = "\n".join(best_lines)
        return poem_so_far
