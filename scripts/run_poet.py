from typing import Annotated

import typer
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from typer import Argument, Option

from poetry_gen.metrics import (
    LinePPLMetric,
    LineSemSimMetric,
    MeanAggregator,
    MetricCombinator,
    PoemPPLMetric,
    RhymeMetric,
)
from poetry_gen.poet import Poet
from poetry_gen.rhymer import Rhymer


def main(
    prompt: Annotated[
        str,
        Argument(help="the prompt to kick-start the poem. Must be shorter than the first line length."),
    ],
    topic: Annotated[
        str,
        Argument(help="the single-word topic of the poem to use for topic infusion with NMF."),
    ],
    line_lengths: Annotated[
        str,
        Option(
            "-l", "--line-lengths",
            help="the expected line lengths in the poem in num. syllables. Must be a string of integers with a dash inbetween e.g. 5-7-5.",
        ),
    ],
    rhyme_scheme: Annotated[
        str,
        Option(            
            "-r", "--rhyme-scheme",
            help="the rhyme scheme of the poem. Must be a string of letter with a dash inbetween e.g. A-B-A.",
        ),
    ],
    model_name: Annotated[
        str,
        Option(
            "-m", "--model-name",
            help="the generative model to use for generation",
        ),
    ] = "gpt2",
):
    line_lengths = [int(length) for length in line_lengths.split("-")]
    rhyme_scheme = rhyme_scheme.split("-")

    rhymer = Rhymer(
        f_word2rhyme=r"/home/local/vanroy/poetry-generation/data/rhymeDictionary_en.pickle",
        f_rhyme2word=r"/home/local/vanroy/poetry-generation/data/rhymeDictionary_inv_en.pickle",
    )

    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token = tokenizer.eos_token

    sentence_trf = SentenceTransformer("all-MiniLM-L6-v2", model_kwargs={"torch_dtype": "bfloat16"})
    metrics = MetricCombinator(
        metrics=[
            LinePPLMetric(
                model=model,
                tokenizer=tokenizer,
            ),
            PoemPPLMetric(
                model=model,
                tokenizer=tokenizer,
            ),
            RhymeMetric(
                rhymer=rhymer,
                rhyme_scheme=rhyme_scheme,
            ),
            LineSemSimMetric(
                model=sentence_trf,
                target="last_line",
                batch_size=4,
                auto_reduce_batch_size=True,
                verbose=False,
            ),
            LineSemSimMetric(
                model=sentence_trf,
                target="FULL",
                batch_size=4,
                auto_reduce_batch_size=True,
                verbose=False,
            ),
        ],
        score_aggregator=MeanAggregator(mean_type="harmonic"),
    )
    poet = Poet(
        combined_metrics=metrics,
        model_or_model_name=model,
        tokenizer=tokenizer,
        device_map="auto",
        rhymer=rhymer,
        nmf_file="/home/local/vanroy/poetry-generation/data/nmf_en_d100_vocab.pickle",
        line_lengths=line_lengths,
        rhyme_scheme=rhyme_scheme,
        num_candidates=128,
        use_torch_compile=False,
        verbose=True,
        batch_size=16,
        max_rhmyme_candidates=4,
    )
    poem = poet.generate_poem(
        prompt=prompt,
        topic=topic,
        do_sample=True,
        top_k=25,
        temperature=0.6,
        repetition_penalty=3.0,
        no_repeat_ngram_size=1,
    )
    print("\n")
    print("Final poem:")
    print(poem)


if __name__ == "__main__":
    typer.run(main)
