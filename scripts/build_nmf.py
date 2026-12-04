import gzip
import json
import re
from pathlib import Path
from typing import Annotated

import typer
from datasets import Dataset, load_dataset
from gensim import corpora, models
from gensim.parsing.preprocessing import (
    preprocess_string,
    remove_stopwords,
    strip_numeric,
    strip_short,
    strip_tags,
)
from tqdm import tqdm
from transformers.pipelines.base import KeyDataset
from typer import Argument, Option

# Web and e-mail addresses, which would otherwise leave words such as "www" and "com" behind
ADDRESS = re.compile(r"\b(?:https?://|www\.)\S+|\S+@\S+|\S+\.(?:com|org|net)\S*")
# Any punctuation or symbol, including curly quotes and dashes (which gensim's strip_punctuation keeps)
NON_WORD = re.compile(r"[^\w\s]|_")


def strip_all_punctuation(text: str) -> str:
    """Remove web and e-mail addresses, and replace every punctuation mark and symbol with a space. For example,
    "“Good” art at www.art.com" becomes " Good  art at  ".
    """
    return NON_WORD.sub(" ", ADDRESS.sub(" ", text))


def main(
    dataset_name_or_file: Annotated[
        str,
        Argument(
            help="Name of a dataset on the HF hub or text file. In the case of a text file,"
            " every line will be considered as a document."
        ),
    ],
    output_file: Annotated[
        Path,
        Argument(
            help="Gzipped JSON file (.json.gz) to save the vocabulary and the word-topic matrix to, for run_poet.py."
        ),
    ],
    dataset_config: Annotated[str | None, Option(help="Dataset config name, if applicable.")] = None,
    data_files: Annotated[
        list[str] | None, Option(help="Only load these files of the dataset, e.g. sample/10BT/000_00000.parquet.")
    ] = None,
    text_column: Annotated[str, Option(help="Column name to use from the dataset.")] = "text",
    do_lower: Annotated[bool, Option(help="Whether to lower-case the data.")] = True,
    vocab_size: Annotated[int, Option(help="Max. vocabulary size to retain.")] = 10_000,
    num_topics: Annotated[int, Option(help="Number of topics for the NMF model")] = 128,
    preprocess_num_proc: Annotated[int, Option(help="Number of processes to use for preprocessing.")] = 4,
    max_docs: Annotated[
        int | None, Option(help="Only use the first documents, streamed instead of downloading the full dataset.")
    ] = None,
):
    pfin = Path(dataset_name_or_file)
    streaming = max_docs is not None

    if pfin.is_file():
        ds = load_dataset("text", data_files=[str(pfin.resolve())], split="train", streaming=streaming)
    else:
        ds = load_dataset(
            dataset_name_or_file, dataset_config, data_files=data_files, split="train", streaming=streaming
        )

    if streaming:
        ds = Dataset.from_list([{"text": row[text_column]} for row in ds.take(max_docs)])
    else:
        ds = ds.rename_column(text_column, "text") if text_column != "text" else ds
        ds = ds.select_columns(["text"])

    custom_filters = [strip_tags, strip_all_punctuation, strip_numeric, remove_stopwords, strip_short]
    if do_lower:
        custom_filters = [lambda x: x.lower(), *custom_filters]

    def apply_filter(text: str):
        return {"processed_tokens": preprocess_string(text, custom_filters)}

    ds = ds.map(apply_filter, input_columns=["text"], num_proc=preprocess_num_proc)

    preprocessed_docs = KeyDataset(ds, "processed_tokens")

    print("Creating and filtering dictionary...")
    dictionary = corpora.Dictionary(preprocessed_docs)
    dictionary.filter_extremes(keep_n=vocab_size)
    corpus = [dictionary.doc2bow(doc) for doc in tqdm(preprocessed_docs, desc="Creating corpus (doc2bow)", unit="doc")]

    print("Training NMF model...")
    nmf_model = models.Nmf(corpus, num_topics=num_topics, id2word=dictionary)

    print("Model trained!")
    print("Some examples...")
    for topic_id, topic_terms in nmf_model.show_topics(num_topics=5, num_words=5, formatted=False):
        terms = ", ".join([term for term, weight in topic_terms])
        print(f"Topic {topic_id}: {terms}")

    # The poet expects one row per word and one column per topic.
    vocab = [dictionary[idx] for idx in range(len(dictionary))]
    nmf = nmf_model.get_topics().T.tolist()
    with gzip.open(output_file, "wt", encoding="utf-8") as fhout:
        json.dump({"vocab": vocab, "nmf": nmf}, fhout)
    print(f"Saved the vocabulary and the NMF matrix to {output_file}")


if __name__ == "__main__":
    typer.run(main)
