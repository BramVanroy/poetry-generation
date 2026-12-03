import string
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import spacy
import typer
from tqdm import tqdm
from typer import Argument, Option


class TextProperty(StrEnum):
    token = "token"
    pos = "pos"
    dep = "dep"
    lemma = "lemma"


def main(
    input_path: Annotated[
        str, Argument(help="Path of the dataset. If the path is a directory, all files in it will be processed.")
    ],
    output_path: Annotated[
        str,
        Argument(
            help="Base path to save the processed dataset. Will be changed depending on text property, e.g. 'output_path.txt'-> 'output_path_token.txt'"
        ),
    ],
    text_properties: Annotated[
        list[TextProperty] | None,
        Option("-p", "--text-properties", help="Text properties to extract from the dataset"),
    ] = None,
    spacy_model: Annotated[str, Option(help="Spacy model to use for tokenization")] = "en_core_web_sm",
    num_workers: Annotated[int, Option(help="Number of workers to use for processing")] = 1,
    batch_size: Annotated[int, Option(help="Batch size for processing input lines")] = 1000,
):
    if text_properties is None:
        text_properties = [TextProperty.token]
    pfin = Path(input_path).resolve()
    text_properties = text_properties if isinstance(text_properties, list) else [text_properties]
    text_properties = [t.value if isinstance(t, TextProperty) else t for t in text_properties]

    files = list(pfin.glob("*")) if pfin.is_dir() else [pfin]

    # A line generator that excludes lines that are too short or contain only digits, spaces or punctuation
    all_lines = (
        line
        for pf in files
        for line in pf.read_text(encoding="utf-8").splitlines()
        if len(line.split()) > 2 and not all(c.isdigit() or c.isspace() or c in string.punctuation for c in line)
    )

    nlp = spacy.load(spacy_model, exclude=["ner"])

    pf_base = Path(output_path).resolve()
    fhs = {
        prop: pf_base.with_name(f"{pf_base.stem}_{prop}{pf_base.suffix}").open("w", encoding="utf-8")
        for prop in text_properties
    }

    docs = nlp.pipe(all_lines, n_process=num_workers, batch_size=batch_size)
    for doc in tqdm(docs, unit="docs", desc="Parsing"):
        for sent in doc.sents:
            for prop in text_properties:
                if prop == "token":
                    fhs[prop].write(" ".join([t.text for t in sent]) + "\n")
                else:
                    fhs[prop].write(" ".join([getattr(t, f"{prop}_") for t in sent]) + "\n")

    for fh in fhs.values():
        fh.close()


if __name__ == "__main__":
    typer.run(main)
