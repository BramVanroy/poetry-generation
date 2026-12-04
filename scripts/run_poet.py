import pickle
from pathlib import Path
from typing import Annotated

import typer
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from typer import Argument, Option

from poetry_gen.metrics import (
    LineNLLMetric,
    LineSemSimMetric,
    MeanAggregator,
    MetricCombinator,
    PoemNLLMetric,
    RhymeMetric,
    SyllableCountMetric,
)
from poetry_gen.metrics.normalizer import MinMaxNormalizer
from poetry_gen.poet import Poet
from poetry_gen.rhymer import Rhymer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main(
    prompt: Annotated[str, Argument(help="Text that starts the poem. Must be shorter than the first line.")] = (
        "An old, silent"
    ),
    line_lengths: Annotated[
        str, Option("-l", "--line-lengths", help="Number of syllables per line, separated by dashes, e.g. 5-7-5.")
    ] = "11-6-8-11-6-8",
    rhyme_scheme: Annotated[
        str, Option("-r", "--rhyme-scheme", help="One letter per line, separated by dashes, e.g. A-B-A.")
    ] = "A-B-A-B-C-B",
    topic: Annotated[str, Option(help="One word that the poem is about. Use an empty string for no topic.")] = "art",
    model_name: Annotated[str, Option("-m", "--model-name", help="Generative model.")] = "openai-community/gpt2",
    num_candidates: Annotated[
        int, Option("-n", "--num-candidates", help="Number of candidates that are generated per line.")
    ] = 1024,
    language: Annotated[str, Option(help="Language for syllable counting with pyphen.")] = "en_US",
    data_dir: Annotated[Path, Option(help="Folder with the rhyme dictionaries.")] = DATA_DIR,
    nmf_file: Annotated[
        Path, Option(help="NMF file from build_nmf.py. Its vocabulary also limits the rhyme words.")
    ] = DATA_DIR / "nmf_en_d100_vocab.pickle",
):
    """Generate a poem with a given rhyme scheme and number of syllables per line."""
    line_lengths = [int(length) for length in line_lengths.split("-")]
    rhyme_scheme = rhyme_scheme.split("-")

    rhymer = Rhymer(
        f_word2rhyme=data_dir / "rhymeDictionary_en.pickle",
        f_rhyme2word=data_dir / "rhymeDictionary_inv_en.pickle",
        # The NMF vocabulary is a list of common words, which make better rhyme words than rare/random ones
        allowed_words=pickle.loads(nmf_file.read_bytes())["vocab"],
    )

    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token = tokenizer.eos_token

    sentence_trf = SentenceTransformer("all-MiniLM-L6-v2", model_kwargs={"torch_dtype": "bfloat16"})

    # Define metric weights. I found these weights to work well with the default parametmers
    metric_weights = {
        LineNLLMetric.name: 0.2,
        PoemNLLMetric.name: 0.1,
        "last_word_nll": 0.3,
        RhymeMetric.name: 0.4,
        "last_line_semantic_similarity": 0.15,
        "full_semantic_similarity": 0.15,
        SyllableCountMetric.name: 0.3,
    }

    metrics = MetricCombinator(
        metrics=[
            LineNLLMetric(
                model=model,
                tokenizer=tokenizer,
            ),
            PoemNLLMetric(
                model=model,
                tokenizer=tokenizer,
            ),
            PoemNLLMetric(
                model=model,
                tokenizer=tokenizer,
                last_word_only=True,
                custom_name="last_word_nll",
            ),
            RhymeMetric(
                rhymer=rhymer,
                rhyme_scheme=rhyme_scheme,
            ),
            LineSemSimMetric(
                model=sentence_trf,
                target="full",
                batch_size=8,
                auto_reduce_batch_size=True,
                verbose=False,
                custom_name="full_semantic_similarity",
            ),
            LineSemSimMetric(
                model=sentence_trf,
                target="last_line",
                batch_size=8,
                auto_reduce_batch_size=True,
                verbose=False,
                custom_name="last_line_semantic_similarity",
            ),
            SyllableCountMetric(language=language, line_lengths=line_lengths),
        ],
        score_normalizer=MinMaxNormalizer(),
        score_aggregator=MeanAggregator(weights=metric_weights, mean_type="harmonic", use_norm_scores=True),
    )

    poet = Poet(
        model_or_model_name=model,
        tokenizer=tokenizer,
        rhymer=rhymer,
        combined_metrics=metrics,
        line_lengths=line_lengths,
        rhyme_scheme=rhyme_scheme,
        num_candidates=num_candidates,
        language=language,
        verbose=True,
        nmf_file=nmf_file if topic else None,
    )

    print(f"Poem for prompt: '{prompt}' and topic: '{topic}'")

    poem = poet.generate_poem(
        prompt=prompt,
        topic=topic,
        do_sample=True,
        temperature=0.9,
        repetition_penalty=2.0,
        no_repeat_ngram_size=3,
    )
    print("\n")
    print("Final poem:")
    print(poem)


if __name__ == "__main__":
    typer.run(main)
