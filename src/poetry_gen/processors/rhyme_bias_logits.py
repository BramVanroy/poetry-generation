import torch
from transformers import LogitsProcessor, PreTrainedTokenizer

from poetry_gen.rhymer import Rhymer


class RhymeBiasLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        rhyme_scheme: list[str] | str,
        strength: float,
        max_rhyme_candidates_to_bias: int,
        verbose: bool,
        current_line_idx: int,
        current_rhyme_letter: str,
        past_lines_list: list[str],
        chosen_rhyme_words: dict[str, set[str]],
        rhymer_instance: Rhymer,
    ):
        self.tokenizer = tokenizer
        self.rhyme_scheme = "".join(rhyme_scheme) if isinstance(rhyme_scheme, list) else rhyme_scheme
        self.strength = strength
        self.max_rhyme_candidates_to_bias = max_rhyme_candidates_to_bias
        self.verbose = verbose

        self.active_rhyme_target_key_word: str | None = None
        self.rhyming_token_sequences: list[list[int]] = []

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            if self.verbose:
                print(
                    f"[RhymeBias] Warning: tokenizer.pad_token_id not set. Using eos_token_id ({self.tokenizer.eos_token_id}) as fallback."
                )

        # Logic from set_current_line_context moved here
        rhyme_key_line_found = False
        for i in range(current_line_idx - 1, -1, -1):
            if i < len(past_lines_list):
                prev_line_rhyme_letter = self.rhyme_scheme[i % len(self.rhyme_scheme)]

                if prev_line_rhyme_letter == current_rhyme_letter:
                    rhyme_key_line_parts = past_lines_list[i].split()
                    if not rhyme_key_line_parts:
                        continue

                    potential_key_word = self._clean_word_for_rhyme(rhyme_key_line_parts[-1])
                    if not potential_key_word and len(rhyme_key_line_parts) > 1:
                        potential_key_word = self._clean_word_for_rhyme(rhyme_key_line_parts[-2])

                    if not potential_key_word:
                        continue

                    self.active_rhyme_target_key_word = potential_key_word
                    rhyme_key_line_found = True
                    if self.verbose:
                        print(
                            f"[RhymeBias] Line {current_line_idx}, Letter '{current_rhyme_letter}': Target key word '{self.active_rhyme_target_key_word}' from line {i} ('{past_lines_list[i]}')"
                        )

                    raw_rhymes = rhymer_instance.get_rhymes(self.active_rhyme_target_key_word)

                    used_for_this_letter = chosen_rhyme_words.get(current_rhyme_letter, set())
                    candidate_rhymes_str = []
                    for r_word in raw_rhymes:
                        cleaned_r_word = self._clean_word_for_rhyme(r_word)
                        if (
                            cleaned_r_word
                            and cleaned_r_word not in used_for_this_letter
                            and cleaned_r_word != self.active_rhyme_target_key_word
                        ):
                            candidate_rhymes_str.append(cleaned_r_word)

                    candidate_rhymes_str = list(dict.fromkeys(candidate_rhymes_str))
                    candidate_rhymes_str = candidate_rhymes_str[: self.max_rhyme_candidates_to_bias]

                    if self.verbose and candidate_rhymes_str:
                        print(
                            f"[RhymeBias] Potential rhyme words for '{self.active_rhyme_target_key_word}': {candidate_rhymes_str}"
                        )

                    for rhyme_word_str_cleaned in candidate_rhymes_str:
                        token_ids_no_space = self.tokenizer.encode(rhyme_word_str_cleaned, add_special_tokens=False)
                        token_ids_with_space = self.tokenizer.encode(
                            " " + rhyme_word_str_cleaned, add_special_tokens=False
                        )

                        if token_ids_no_space and token_ids_no_space not in self.rhyming_token_sequences:
                            self.rhyming_token_sequences.append(token_ids_no_space)
                        if (
                            token_ids_with_space
                            and token_ids_with_space != token_ids_no_space
                            and token_ids_with_space not in self.rhyming_token_sequences
                        ):
                            self.rhyming_token_sequences.append(token_ids_with_space)

                    if self.verbose and self.rhyming_token_sequences:
                        print(f"[RhymeBias] Tokenized rhyme sequences count: {len(self.rhyming_token_sequences)}")
                    break

        if not rhyme_key_line_found and self.verbose:
            print(
                f"[RhymeBias] Line {current_line_idx}, Letter '{current_rhyme_letter}': No prior line found to rhyme with for this letter, or no valid key word. This is expected for the first line of a rhyme group."
            )

    def _clean_word_for_rhyme(self, word: str) -> str:
        word = word.lower().strip()
        punctuations = ",.!?;:'\"()[]{}<>"
        while word and word[-1] in punctuations:
            word = word[:-1]
        while word and word[0] in punctuations:
            word = word[1:]
        return word.strip()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self.active_rhyme_target_key_word or not self.rhyming_token_sequences:
            return scores

        batch_size = scores.shape[0]
        bias_applied_flag = False

        for i in range(batch_size):
            current_input_ids_for_item = input_ids[i]

            if self.tokenizer.pad_token_id is not None:
                actual_token_ids = current_input_ids_for_item[
                    current_input_ids_for_item != self.tokenizer.pad_token_id
                ]
            else:
                actual_token_ids = current_input_ids_for_item

            if len(actual_token_ids) == 0:
                continue

            bias_mask_for_item = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)

            for rhyme_token_id_seq in self.rhyming_token_sequences:
                if not rhyme_token_id_seq:
                    continue

                first_token_of_rhyme = rhyme_token_id_seq[0]
                bias_mask_for_item[first_token_of_rhyme] = True

                if len(rhyme_token_id_seq) > 1:
                    for k in range(1, len(rhyme_token_id_seq)):
                        prefix_to_match = rhyme_token_id_seq[:k]

                        if len(actual_token_ids) >= k:
                            if torch.equal(
                                actual_token_ids[-k:], torch.tensor(prefix_to_match, device=actual_token_ids.device)
                            ):
                                next_token_in_rhyme_seq = rhyme_token_id_seq[k]
                                bias_mask_for_item[next_token_in_rhyme_seq] = True
                                bias_applied_flag = True
                                if self.verbose:
                                    decoded_prefix = self.tokenizer.decode(prefix_to_match)
                                    decoded_next = self.tokenizer.decode([next_token_in_rhyme_seq])
                                    print(
                                        f"[RhymeBias] Batch {i}, Matched prefix '{decoded_prefix}', biasing next token '{decoded_next}' ({next_token_in_rhyme_seq})"
                                    )

            if torch.any(bias_mask_for_item):  # Check if any bias is to be applied for this item
                scores[i] += bias_mask_for_item * self.strength
                bias_applied_flag = True  # set flag if any first token is biased

        if self.verbose and bias_applied_flag:
            print(f"[RhymeBias] Applied bias with strength {self.strength}.")

        return scores
