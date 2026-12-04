import functools
import gc
from enum import StrEnum

import torch

# Words that rarely end a line of verse, because they belong with the word that follows them.
WEAK_LINE_END_WORDS = frozenset(
    "a an the this these those my your his its our their no every each some any of to in on at by for with from as"  # noqa: SIM905
    " into onto upon about over under than like and or but nor so yet if that which who whom whose when where while"
    " because although though is are was were been being am do does did have has had will would shall should can"
    " could may might must i he she we they not".split()
)


class PromptLengthClassification(StrEnum):
    Incomplete = "incomplete"
    Complete = "complete"


def naive_count_syllables(text: str) -> tuple[int, int]:
    """Estimates the minimum and maximum number of syllables in a word.

    Args:
        text: The text to analyze. Will be split on white-space and individual tokens will be analyzed.

    Returns:
        A pair of integers (min_syllables, max_syllables) representing the estimated minimum and maximum number of
        syllables in the text.
    """
    vowels = set("aeiou")
    text = text.lower()
    min_syll = 0
    max_syll = 0
    on_vowel = False
    in_diphthong = False
    last_char = ""

    for word in text.split():
        for c in word:
            is_vowel = c in vowels or (c == "y" and last_char not in vowels)

            if is_vowel:
                if not on_vowel:
                    # Transition from consonant to vowel marks a new syllable.
                    min_syll += 1
                    max_syll += 1
                    in_diphthong = False
                elif not in_diphthong and c != last_char:
                    # Multiple vowels mark a diphthong, which may increase the syllable count.
                    max_syll += 1
                    in_diphthong = True
            else:
                in_diphthong = False

            on_vowel = is_vowel
            last_char = c

        # Adjust syllable count for special cases at the end of the word
        if word.endswith("e") and len(word) > 1 and word[-2] not in vowels:
            # Final 'e' is usually silent unless the word is a single character.
            min_syll = max(1, min_syll - 1)
        if word.endswith("y") and not on_vowel:
            # Final 'y' following a consonant can add a syllable.
            max_syll += 1

    return min_syll, max_syll


def auto_batch_size_reduction(method):
    """Custom decorator that will try to reduce the batch size if an OutOfMemoryError is raised in CUDA. If the
    batch size is already 1, it will raise a ValueError. If the instance attribute `auto_reduce_batch_size` is False,
    it will not reduce the batch size and will instead immediately raise the OutOfMemoryError.

    The decorated method must belong to an object with the attributes `auto_reduce_batch_size`, `batch_size` and
    `verbose`. The batch size is halved after each failure and the method is called again.

    Args:
        method (Callable): The method to wrap.

    Returns:
        wrapper (Callable): The wrapped method.

    Raises:
        ValueError: If an OutOfMemoryError occurs while the batch size is already 1.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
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
                    gc.collect()
        else:
            return method(self, *args, **kwargs)

    return wrapper
