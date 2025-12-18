from dataclasses import dataclass, field
from os import PathLike
from collections.abc import Sequence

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

from poetry_gen.metrics import SyllableCountMetric
from poetry_gen.metrics.combine_metrics import MetricCombinator
from poetry_gen.poem import Poem
from poetry_gen.processors.disable_eos import DisableEosLogits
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
    language: str = "en_US"
    verbose: bool = False
    model_init_kwargs: dict = field(default_factory=dict)
    tokenizer_init_kwargs: dict = field(default_factory=dict)
    model: PreTrainedModel = field(init=False)
    scheme2words: dict[str, set[str]] = field(init=False)
    chosen_rhyme_words: dict[str, set[str]] = field(init=False)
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
        only_return_generation: bool = True,
        **gen_kwargs,
    ) -> list[str]:
        """
        Generate a line from a prompt.

        :param prompt: initial text that serves as a prompt
        :param only_return_generation: whether to only return the generations
        :param gen_kwargs: keyword argyments to pass to the generate call
        :return: the generated line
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
            else:
                prior_processor = InfusePriorLogits.from_nmf(
                    self.nmf_file,
                    tokenizer_or_name=self.tokenizer,
                    topic=topic,
                    verbose=False,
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
            )

            if prior_processor is not None:
                logits_processor.append(prior_processor)

            logits_processor.append(no_punctstart_constraint)
            logits_processor = LogitsProcessorList(logits_processor)

            generated = self.model.generate(
                **encoded,
                stopping_criteria=stopping_criteria,
                logits_processor=logits_processor,
                pad_token_id=self.tokenizer.eos_token_id,
                **gen_kwargs,
            )
            if only_return_generation:
                generated_tokens = generated[:, encoded.input_ids.shape[-1] :]
            else:
                generated_tokens = generated
            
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

        lines = list({line.strip() for line in lines if line.strip()})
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
        curr_line_len_goal = self.line_lengths[0]
        if num_syllables > curr_line_len_goal:
            raise ValueError(
                f"Prompt is longer ({num_syllables}) than current 'line_lengths' ({curr_line_len_goal}), which is"
                f" not allowed. 'prompt' input must be equal to or shorter than 'line_lengths'."
            )
        else:
            return curr_line_len_goal - num_syllables

    def choose_best_line(self, line_candidates: list[str], line_idx: str, past_lines: list[str] | None) -> str:
        if self.verbose:
            print(f"Choosing best line for line {line_idx}...")
        rhyme_letter = self.rhyme_scheme[line_idx]
        rhyme_words = self.scheme2words[rhyme_letter]

        scores = self.combined_metrics.batch_score(line_candidates, past_lines=past_lines)

        if self.verbose:
            print(f"Scores for line {line_idx}:")
            for line, score in zip(line_candidates, scores):
                print(f"  - '{line}': {score}")
        
        higher_is_better = self.combined_metrics.score_aggregator.consider_higher_better
        cand_scores = zip(line_candidates, scores)
        cand_scores = sorted(cand_scores, key=lambda x: x[1], reverse=higher_is_better)

        best_line = cand_scores[0][0]

        if not self.scheme2words[rhyme_letter]:
            rhyme_words = self.rhymer.get_rhyming_words(best_line.split()[-1].strip().lower())
            self.scheme2words[rhyme_letter] = set(rhyme_words)

        # Add last word to the rhyme words for this letter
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
            prompt, topic=topic, line_idx=0, syll_len=self.line_lengths[0], only_return_generation=False, **gen_kwargs
        )
        first_line = self.choose_best_line(first_line_cands, 0, None)
        if self.verbose:
            print("Finished completing the first line!")

        best_lines = [first_line]

        for line_idx in range(1, len(self.rhyme_scheme)):
            if self.verbose:
                print(f"Generating line {line_idx}...")
            past_lines = best_lines[:line_idx]

            poem_so_far = " ".join(best_lines)
            syll_len = self.line_lengths[line_idx]
            line_cands = self._generate_line_candidates(
                poem_so_far, topic=topic, line_idx=line_idx, syll_len=syll_len, **gen_kwargs
            )
            best_line = self.choose_best_line(line_cands, line_idx, past_lines)
            best_lines.append(best_line)
            if self.verbose:
                print(f"Finished generating line {line_idx}!")

        poem_so_far = "\n".join(best_lines)
        return poem_so_far


@dataclass
class SteeredPoet(Poet):
    """
    Variant of `Poet` that steers the model by adding sparse auto-encoder features to intermediate layers.

    Instead of manipulating the final token probabilities (as done with the NMF prior in `Poet`), this class
    computes a steering vector for a given topic using a provided sparse autoencoder and injects that vector
    into chosen decoder layers during generation.
    """

    sparse_autoencoder: torch.nn.Module | None = None
    steering_layers: Sequence[int] = field(default_factory=list)
    steering_coefficients: float | Sequence[float] = 1.0
    steering_prompt_template: str = "{topic}"
    _steering_cache: dict[str, dict[int, torch.Tensor]] = field(init=False, default_factory=dict)

    def __post_init__(self):
        if self.sparse_autoencoder is None:
            raise ValueError("`sparse_autoencoder` must be provided when using SteeredPoet.")
        if not self.steering_layers:
            raise ValueError("`steering_layers` cannot be empty for SteeredPoet.")

        super().__post_init__()
        self.sparse_autoencoder = self.sparse_autoencoder.to(self.model.device)

        if isinstance(self.steering_coefficients, (int, float)):
            coeffs = [float(self.steering_coefficients)] * len(self.steering_layers)
        else:
            coeffs = list(self.steering_coefficients)
            if len(coeffs) == 1 and len(self.steering_layers) > 1:
                coeffs = coeffs * len(self.steering_layers)

        if len(coeffs) != len(self.steering_layers):
            raise ValueError(
                "`steering_coefficients` must either be a single float or have the same length as `steering_layers`."
            )

        self._steering_coefficients = coeffs

    def _get_decoder_layers(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        raise ValueError("Could not identify decoder layers on the provided model for steering.")

    def _encode_with_sae(self, activations: torch.Tensor) -> torch.Tensor:
        sae = self.sparse_autoencoder
        if hasattr(sae, "encode"):
            return sae.encode(activations)
        if hasattr(sae, "encoder"):
            return sae.encoder(activations)

        sae_out = sae(activations)
        if isinstance(sae_out, tuple):
            return sae_out[1] if len(sae_out) > 1 else sae_out[0]
        return sae_out

    def _decode_with_sae(self, latents: torch.Tensor) -> torch.Tensor:
        sae = self.sparse_autoencoder
        if hasattr(sae, "decode"):
            return sae.decode(latents)
        if hasattr(sae, "decoder"):
            return sae.decoder(latents)

        try:
            decoded = sae(latents)
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(
                "Sparse autoencoder must expose a `decode` method or `decoder` module to build steering vectors."
            ) from exc

        return decoded[0] if isinstance(decoded, tuple) else decoded

    def _build_steering_vectors(self, topic: str) -> dict[int, torch.Tensor]:
        if topic in self._steering_cache:
            return self._steering_cache[topic]

        try:
            steering_prompt = (
                self.steering_prompt_template.format(topic=topic) if self.steering_prompt_template else topic
            )
        except KeyError as exc:
            raise ValueError("`steering_prompt_template` must only contain a `{topic}` placeholder.") from exc
        encoded = self.tokenizer(steering_prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**encoded, output_hidden_states=True, use_cache=False)

        if outputs.hidden_states is None:
            raise ValueError("Model must return hidden states to compute steering vectors.")

        vectors: dict[int, torch.Tensor] = {}
        for layer_idx, coeff in zip(self.steering_layers, self._steering_coefficients):
            try:
                hidden_state = outputs.hidden_states[layer_idx + 1]
            except IndexError as exc:
                raise ValueError(
                    f"Requested steering layer {layer_idx}, but model only returned {len(outputs.hidden_states) - 1} "
                    "decoder layer hidden states."
                ) from exc

            token_act = hidden_state[:, -1] if hidden_state.dim() == 3 else hidden_state
            latents = self._encode_with_sae(token_act)
            decoded = self._decode_with_sae(latents)

            if decoded.dim() == 2:
                decoded = decoded.unsqueeze(1)

            vectors[layer_idx] = decoded.to(self.model.device) * coeff

        self._steering_cache[topic] = vectors
        return vectors

    def _register_steering_hooks(self, steering_vectors: dict[int, torch.Tensor]):
        handles = []
        decoder_layers = self._get_decoder_layers()

        for layer_idx in self.steering_layers:
            layer_module = decoder_layers[layer_idx]
            vector = steering_vectors[layer_idx]

            def _hook(_module, _input, output, steer_vector=vector):
                if isinstance(output, tuple):
                    hidden = output[0]
                    steer = steer_vector.to(hidden.device)
                    if steer.dim() == 2:
                        steer = steer.unsqueeze(1)
                    steered_hidden = hidden + steer
                    return (steered_hidden, *output[1:])

                steer = steer_vector.to(output.device)
                if steer.dim() == 2:
                    steer = steer.unsqueeze(1)
                return output + steer

            handles.append(layer_module.register_forward_hook(_hook))

        return handles

    @torch.inference_mode()
    @auto_batch_size_reduction
    def _generate_line_candidates(
        self,
        prompt: str,
        *,
        line_idx: int,
        syll_len: int,
        topic: str | None = None,
        only_return_generation: bool = True,
        **gen_kwargs,
    ) -> list[str]:
        print(f"# Generating line {line_idx} with syllable length {syll_len} with prompt '{prompt}'")
        prompt_batched = [prompt] * self.num_candidates
        lines = []

        disable_eos = DisableEosLogits(tokenizer=self.tokenizer)
        steer_handles = []

        if topic:
            steer_vectors = self._build_steering_vectors(topic)
            steer_handles = self._register_steering_hooks(steer_vectors)

        try:
            for batch_idx in trange(
                0, len(prompt_batched), self.batch_size, disable=not self.verbose, desc="Generating lines", leave=False
            ):
                batch = prompt_batched[batch_idx : batch_idx + self.batch_size]
                encoded = self.tokenizer(batch, return_tensors="pt").to(self.model.device)

                line_stopper = MaxSyllLineStopper(
                    tokenizer=self.tokenizer,
                    syllable_metric=self.syllable_metric,
                    line_len_goal=syll_len,
                    prompt_length=encoded.input_ids.shape[-1],
                )
                stopping_criteria = StoppingCriteriaList([line_stopper])

                logits_processor = [disable_eos]
                no_punctstart_constraint = NoStartPunctLogits(
                    tokenizer=self.tokenizer,
                    prompt_length=encoded.input_ids.shape[-1],
                )
                logits_processor.append(no_punctstart_constraint)
                logits_processor = LogitsProcessorList(logits_processor)

                generated = self.model.generate(
                    **encoded,
                    stopping_criteria=stopping_criteria,
                    logits_processor=logits_processor,
                    pad_token_id=self.tokenizer.eos_token_id,
                    **gen_kwargs,
                )
                if only_return_generation:
                    generated_tokens = generated[:, encoded.input_ids.shape[-1] :]
                else:
                    generated_tokens = generated

                generated_lines = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

                trimmed_lines = []
                for line in generated_lines:
                    if self.verbose:
                        init_syll = self.syllable_metric.count_syllables_pyphen(line)
                        print(f"Line '{line}' has {init_syll} syllables.")

                    while (num_syll := self.syllable_metric.count_syllables_pyphen(line)) > syll_len:
                        if self.verbose:
                            print(
                                f"Trimming line '{line}' to fit syllable length {syll_len} (currently {num_syll})..."
                            )
                        line = " ".join(line.split()[:-1])

                    trimmed_lines.append(line)

                lines.extend(trimmed_lines)
        finally:
            for handle in steer_handles:
                handle.remove()

        lines = list({line.strip() for line in lines if line.strip()})
        return lines
