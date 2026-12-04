import pickle
from pathlib import Path
from typing import Annotated

import typer
from datasets import load_dataset
from gensim import corpora, models
from gensim.parsing.preprocessing import (
    preprocess_string,
    remove_stopwords,
    strip_numeric,
    strip_punctuation,
    strip_tags,
)
from tqdm import tqdm
from transformers.pipelines.base import KeyDataset
from typer import Argument, Option

# L1 norm werkt beter
# https://scikit-learn.org/stable/auto_examples/applications/plot_topics_extraction_with_nmf_lda.html


def main(
    dataset_name_or_file: Annotated[
        str,
        Argument(
            help="Name of a dataset on the HF hub or text file. In the case of a text file,"
            " every line will be considered as a document."
        ),
    ],
    output_file: Annotated[
        Path, Argument(help="Pickle file to save the vocabulary and the word-topic matrix to, for run_poet.py.")
    ],
    dataset_config: Annotated[str | None, Option(help="Dataset config name, if applicable.")] = None,
    text_column: Annotated[str, Option(help="Column name to use from the dataset.")] = "text",
    do_lower: Annotated[bool, Option(help="Whether to lower-case the data.")] = True,
    vocab_size: Annotated[int, Option(help="Max. vocabulary size to retain.")] = 10_000,
    num_topics: Annotated[int, Option(help="Number of topics for the NMF model")] = 128,
    preprocess_num_proc: Annotated[int, Option(help="Number of processes to use for preprocessing.")] = 4,
):
    pfin = Path(dataset_name_or_file)

    if pfin.exists() and pfin.is_file():
        ds = load_dataset("text", data_files={"train": [str(pfin.resolve())]})
    else:
        ds = load_dataset(dataset_name_or_file, dataset_config)
        if "text" not in ds["train"].column_names:
            ds = ds.rename_column(text_column, "text")

    ds = ds["train"]
    ds = ds.select_columns(["text"])

    # Step 1: Preprocessing (remove HTML tags, punctuation, numbers, and stopwords)
    custom_filters = [strip_tags, strip_punctuation, strip_numeric, remove_stopwords]
    if do_lower:
        custom_filters = [lambda x: x.lower(), *custom_filters]

    def apply_filter(text: str):
        return {"processed_tokens": preprocess_string(text, custom_filters)}

    ds = ds.map(apply_filter, input_columns=["text"], num_proc=preprocess_num_proc)

    preprocessed_docs = KeyDataset(ds, "processed_tokens")

    # Step 2: Create a Dictionary and Term-Document Matrix
    print("Creating and filtering dictionary...")
    dictionary = corpora.Dictionary(preprocessed_docs)
    dictionary.filter_extremes(keep_n=vocab_size)
    corpus = [dictionary.doc2bow(doc) for doc in tqdm(preprocessed_docs, desc="Creating corpus (doc2bow)", unit="doc")]

    # Step 3: Train NMF
    print("Training NMF model...")
    nmf_model = models.Nmf(corpus, num_topics=num_topics, id2word=dictionary)

    # Step 4: Inspect Topics
    print("Model trained!")
    print("Some examples...")
    for topic_id, topic_terms in nmf_model.show_topics(num_topics=5, num_words=5, formatted=False):
        terms = ", ".join([term for term, weight in topic_terms])
        print(f"Topic {topic_id}: {terms}")

    # The poet expects one row per word and one column per topic.
    vocab = [dictionary[idx] for idx in range(len(dictionary))]
    nmf = nmf_model.get_topics().T.tolist()
    output_file.write_bytes(pickle.dumps({"vocab": vocab, "nmf": nmf}))
    print(f"Saved the vocabulary and the NMF matrix to {output_file}")


if __name__ == "__main__":
    typer.run(main)
