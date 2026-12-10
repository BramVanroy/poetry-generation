from collections.abc import Iterator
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

from poetry_gen.metrics import Score, SyllableCountMetric
from poetry_gen.metrics.combine_metrics import MetricCombinator
from poetry_gen.processors.disable_eos import DisableEosLogits
from poetry_gen.processors.no_start_punct_logits import NoStartPunctLogits
from poetry_gen.processors.prior_logits import InfusePriorLogits
from poetry_gen.processors.rhyme_bias_logits import RhymeBiasLogitsProcessor
from poetry_gen.processors.syll_count_stop import MaxSyllLineStopper
from poetry_gen.rhymer import Rhymer, cmu_rhyme_keys
from poetry_gen.utils import WEAK_LINE_END_WORDS, auto_batch_size_reduction, naive_count_syllables


@dataclass
class ScoredLine:
    """A line candidate with its combined score and its score per metric.

    Args:
        text: The candidate.
        score: The combined score of all metrics.
        metric_scores: The score of each metric, with the normalized value in `norm_value` if the metrics use a
            normalizer.
    """

    text: str
    score: float
    metric_scores: list[Score]


@dataclass
class PoemLine:
    """A chosen line of a poem with the candidates it was chosen from.

    Args:
        index: Index of the line in the poem.
        text: The chosen line.
        rhyme_words: The words that the line had to end on, or None if the end of the line was free.
        candidates: All scored candidates, best first. The first one is the chosen line.
    """

    index: int
    text: str
    rhyme_words: list[str] | None
    candidates: list[ScoredLine]


@dataclass
class Poet:
    """Generates poems line by line. For each line it generates multiple candidates with a language model, scores
    them with the combined metrics and picks the best one.

    Args:
        model_or_model_name: Model to use, or the name or path of the model to load.
        rhymer: Rhymer that finds rhyming words for the last word of a line.
        combined_metrics: Metrics that score the candidates. Must have a `score_aggregator`.
        tokenizer: Tokenizer to use. If None, the tokenizer of the model is loaded.
        line_lengths: Number of syllables per line, as one number for all lines or as a list with one number per
            line.
        rhyme_scheme: Rhyme scheme with one letter per line, e.g. "AABB".
        num_candidates: Number of candidates per line. A higher value takes more time but gives a better chance of
            a good line.
        batch_size: Initial batch size for generation.
        nmf_file: File with the NMF data. Required if a poem is generated with a topic.
        device_map: Device map for loading the model. Only used if a model name is given.
        use_torch_compile: Whether to compile the model with torch.compile.
        auto_reduce_batch_size: Whether to reduce the batch size automatically after a CUDA out-of-memory error.
        language: Language code for counting syllables, e.g. "en_US".
        verbose: Whether to print progress information.
        model_init_kwargs: Keyword arguments for loading the model.
        tokenizer_init_kwargs: Keyword arguments for loading the tokenizer.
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
    device_map: str | dict | None = None
    use_torch_compile: bool = False
    auto_reduce_batch_size: bool = True
    language: str = "en_US"
    verbose: bool = False
    model_init_kwargs: dict = field(default_factory=dict)
    tokenizer_init_kwargs: dict = field(default_factory=dict)
    model: PreTrainedModel = field(init=False)
    chosen_rhyme_words: dict[str, set[str]] = field(init=False)
    prior_processors: dict[str, InfusePriorLogits] = field(init=False, default_factory=dict)
    syllable_metric: SyllableCountMetric = field(init=False)

    def __post_init__(self):
        if getattr(self.combined_metrics, "score_aggregator", None) is None:
            raise ValueError(
                "The 'combined_metrics' object must have a 'score_aggregator' attribute when working with Poet."
            )

        if isinstance(self.model_or_model_name, str):
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_or_model_name, device_map=self.device_map, **self.model_init_kwargs
            )
        elif isinstance(self.model_or_model_name, PreTrainedModel):
            self.model = self.model_or_model_name
        else:
            raise ValueError("'model_or_model_name' must be a string or a PreTrainedModel instance.")

        self.model.eval()
        if self.use_torch_compile:
            try:
                self.model = torch.compile(self.model)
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
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.chosen_rhyme_words = {letter: set() for letter in self.rhyme_scheme}
        self._initial_batch_size = self.batch_size

        self.line_lengths = (
            self.line_lengths if isinstance(self.line_lengths, list) else [self.line_lengths] * len(self.rhyme_scheme)
        )
        if len(self.line_lengths) != len(self.rhyme_scheme):
            raise ValueError(
                f"'line_lengths' must be an int or a list with a length equal to the length of 'rhyme_scheme' "
                f"({len(self.line_lengths)})."
            )

        self.syllable_metric = SyllableCountMetric(language=self.language)

    @torch.inference_mode()
    @auto_batch_size_reduction
    def _generate_line_candidates(
        self,
        prompt: str,
        *,
        line_idx: int,
        syll_len: int,
        topic: str | None = None,
        rhyme_words: list[str] | None = None,
        only_return_generation: bool = True,
        **gen_kwargs,
    ) -> list[str]:
        """Generate candidates for one line. Candidates that are too long lose words at the end until they fit.
        Whitespace inside a candidate becomes a single space.

        Args:
            prompt: Text that the line continues.
            line_idx: Index of the line in the poem.
            syll_len: Maximum number of syllables of a candidate.
            topic: Topic that steers the generation. Requires `nmf_file`.
            rhyme_words: Words that the line has to end on. If None or empty, the end of the line is free.
            only_return_generation: Whether to leave the prompt out of the candidates.
            **gen_kwargs (Any): Keyword arguments for the `generate` call of the model.

        Returns:
            The unique, non-empty candidates, in the order of generation.

        Raises:
            ValueError: If a topic is given without an `nmf_file`.
        """
        print(f"# Generating line {line_idx} with syllable length {syll_len} with prompt '{prompt}'")
        prompt_batched = [prompt] * self.num_candidates
        lines = []

        # We do not want to generate EOS tokens, since stopping is controlled by the stopping criteria.
        disable_eos = DisableEosLogits(tokenizer=self.tokenizer)

        prior_processor = None
        if topic:
            if not self.nmf_file:
                raise ValueError("If a topic is provided, an NMF file must be provided in initialization as well.")
            if topic not in self.prior_processors:
                self.prior_processors[topic] = InfusePriorLogits.from_nmf(
                    self.nmf_file,
                    tokenizer_or_name=self.tokenizer,
                    topic=topic,
                    verbose=False,
                )
            prior_processor = self.prior_processors[topic]

        rhyme_processor = None
        if rhyme_words:
            rhyme_processor = RhymeBiasLogitsProcessor(
                tokenizer=self.tokenizer,
                syllable_metric=self.syllable_metric,
                rhyme_words=rhyme_words,
                line_len_goal=syll_len,
                prompt_length=len(self.tokenizer(prompt).input_ids),
            )

        for batch_idx in trange(
            0, len(prompt_batched), self.batch_size, disable=not self.verbose, desc="Generating lines", leave=False
        ):
            batch = prompt_batched[batch_idx : batch_idx + self.batch_size]
            encoded = self.tokenizer(batch, return_tensors="pt").to(self.model.device)

            # Stopping criteria
            line_stopper = MaxSyllLineStopper(
                tokenizer=self.tokenizer,
                syllable_metric=self.syllable_metric,
                line_len_goal=syll_len,
                prompt_length=encoded.input_ids.shape[-1],
            )
            stopping_criteria = StoppingCriteriaList([line_stopper])

            # Logits processors
            logits_processor = [disable_eos]
            no_punctstart_constraint = NoStartPunctLogits(
                tokenizer=self.tokenizer,
                prompt_length=encoded.input_ids.shape[-1],
                require_word_start=line_idx > 0,
            )

            if prior_processor is not None:
                logits_processor.append(prior_processor)

            logits_processor.append(no_punctstart_constraint)
            if rhyme_processor is not None:
                # Last in the list, because it has to overrule DisableEosLogits after the rhyme word.
                logits_processor.append(rhyme_processor)
            logits_processor = LogitsProcessorList(logits_processor)

            generated = self.model.generate(
                **encoded,
                stopping_criteria=stopping_criteria,
                logits_processor=logits_processor,
                pad_token_id=self.tokenizer.eos_token_id,
                **gen_kwargs,
            )
            generated_tokens = generated[:, encoded.input_ids.shape[-1] :] if only_return_generation else generated

            generated_lines = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

            # Trim lines to at most the desired syllable length
            trimmed_lines = []
            for line in generated_lines:
                if self.verbose:
                    init_syll = self.syllable_metric.count_syllables_pyphen(line)
                    print(f"Line '{line}' has {init_syll} syllables.")

                while (num_syll := self.syllable_metric.count_syllables_pyphen(line)) > syll_len:
                    if self.verbose:
                        print(f"Trimming line '{line}' to fit syllable length {syll_len} (currently {num_syll})...")
                    line = " ".join(line.split()[:-1])

                trimmed_lines.append(line)

            lines.extend(trimmed_lines)

        return [line for line in dict.fromkeys(" ".join(line.split()) for line in lines) if line]

    def _verify_init_prompt(self, prompt: str) -> int:
        """Count how many syllables the first line still needs after the prompt.

        Args:
            prompt: The prompt to verify.

        Returns:
            Number of syllables that are missing from the first line.

        Raises:
            ValueError: If the prompt has more syllables than the first line may have.
        """
        num_syllables = naive_count_syllables(prompt)[1]
        curr_line_len_goal = self.line_lengths[0]
        if num_syllables > curr_line_len_goal:
            raise ValueError(
                f"Prompt is longer ({num_syllables}) than current 'line_lengths' ({curr_line_len_goal}), which is"
                f" not allowed. 'prompt' input must be equal to or shorter than 'line_lengths'."
            )
        else:
            return curr_line_len_goal - num_syllables

    def rank_candidates(
        self, line_candidates: list[str], line_idx: int, past_lines: list[str] | None
    ) -> list[ScoredLine]:
        """Score the candidates of a line and sort them from best to worst. The last word of the best candidate
        becomes a used rhyme word of its rhyme letter, so that later lines with that letter do not repeat it.
        Candidates that end on a weak word (such as "the") or on a word fragment are left out, unless no candidate
        is left.

        Args:
            line_candidates: The candidates of the line.
            line_idx: Index of the line in the poem.
            past_lines: The lines of the poem before this line.

        Returns:
            The scored candidates, best first.
        """
        if self.verbose:
            print(f"Choosing best line for line {line_idx}...")
        line_candidates = [
            line
            for line in line_candidates
            if (word := Rhymer.last_word(line)) not in WEAK_LINE_END_WORDS and word in cmu_rhyme_keys()[0]
        ] or line_candidates

        aggregator = self.combined_metrics.score_aggregator
        metric_scores = self.combined_metrics.batch_score(line_candidates, past_lines=past_lines, aggregate=False)
        ranked = sorted(
            (
                ScoredLine(text=line, score=aggregator(scores), metric_scores=scores)
                for line, scores in zip(line_candidates, metric_scores, strict=True)
            ),
            key=lambda cand: cand.score,
            reverse=aggregator.consider_higher_better,
        )

        if self.verbose:
            print(f"Scores for line {line_idx}:")
            for cand in ranked:
                print(f"  - '{cand.text}': {cand.score}")

        best_line = ranked[0].text
        self.chosen_rhyme_words[self.rhyme_scheme[line_idx]].add(best_line.split()[-1].strip().lower())

        if self.verbose:
            print(f"Finished choosing best line for line {line_idx}: '{best_line}'!")

        return ranked

    def choose_best_line(self, line_candidates: list[str], line_idx: int, past_lines: list[str] | None) -> str:
        return self.rank_candidates(line_candidates, line_idx, past_lines)[0].text

    def iter_poem(
        self,
        prompt: str,
        topic: str | None = None,
        **gen_kwargs,
    ) -> Iterator[PoemLine]:
        """Generate a poem line by line and yield every line as soon as it is chosen, together with all scored
        candidates. Each line continues the best candidates of the earlier lines. The rhyme scheme sets the number
        of lines: "AABB" gives four lines.

        Args:
            prompt: Text that starts the first line.
            topic: Topic that steers the generation. Requires `nmf_file`.
            **gen_kwargs (Any): Keyword arguments for the `generate` call of the model. `max_new_tokens` is 50 per line
                by default.

        Yields:
            One `PoemLine` per line of the poem.
        """
        gen_kwargs["max_new_tokens"] = gen_kwargs.get("max_new_tokens", 50)
        self.chosen_rhyme_words = {letter: set() for letter in self.rhyme_scheme}
        best_lines = []

        for line_idx in range(len(self.rhyme_scheme)):
            if self.verbose:
                print(f"Generating line {line_idx}...")
            rhyme_words = None
            if line_idx == 0:
                # The first line completes the prompt, so the prompt is part of the line.
                line_prompt = prompt
            else:
                line_prompt = " ".join(best_lines)
                first_rhyme_idx = self.rhyme_scheme.index(self.rhyme_scheme[line_idx])
                if first_rhyme_idx < line_idx:
                    options = self.rhymer.get_rhyme_options(Rhymer.last_word(best_lines[first_rhyme_idx]))
                    rhyme_words = [
                        word for word in options if word not in self.chosen_rhyme_words[self.rhyme_scheme[line_idx]]
                    ]

            line_cands = self._generate_line_candidates(
                line_prompt,
                topic=topic,
                line_idx=line_idx,
                syll_len=self.line_lengths[line_idx],
                rhyme_words=rhyme_words,
                only_return_generation=line_idx > 0,
                **gen_kwargs,
            )
            ranked = self.rank_candidates(line_cands, line_idx, best_lines or None)
            best_lines.append(ranked[0].text)
            if self.verbose:
                print(f"Finished generating line {line_idx}!")
            yield PoemLine(index=line_idx, text=ranked[0].text, rhyme_words=rhyme_words, candidates=ranked)

    def generate_poem(
        self,
        prompt: str,
        topic: str | None = None,
        **gen_kwargs,
    ) -> str:
        """Generate a poem line by line with `iter_poem`.

        Args:
            prompt: Text that starts the first line.
            topic: Topic that steers the generation. Requires `nmf_file`.
            **gen_kwargs (Any): Keyword arguments for the `generate` call of the model. `max_new_tokens` is 50 per line
                by default.

        Returns:
            The poem as a string with one line of text per poem line.
        """
        return "\n".join(line.text for line in self.iter_poem(prompt, topic=topic, **gen_kwargs))
