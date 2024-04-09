import string
from enum import Enum
from pathlib import Path
from typing import Annotated, Generator

import spacy
import typer
from tqdm import tqdm
from typer import Argument, Option


app = typer.Typer()


class TextProperty(str, Enum):
    token = "token"
    pos = "pos"
    dep = "dep"
    lemma = "lemma"


def yield_batches(lines: Generator[str, None, None], batch_size: int) -> Generator[list[str], None, None]:
    batch = []
    for line in lines:
        batch.append(line)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


@app.command()
def preprocess(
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
        list[TextProperty], Option("-p", "--text-properties", help="Text properties to extract from the dataset")
    ] = [TextProperty.token],
    spacy_model: Annotated[str, Option(help="Spacy model to use for tokenization")] = "en_core_web_sm",
    num_workers: Annotated[int, Option(help="Number of workers to use for processing")] = 1,
):
    pfin = Path(input_path).resolve()
    text_properties = text_properties if isinstance(text_properties, list) else [text_properties]
    text_properties = [t.value if isinstance(t, TextProperty) else t for t in text_properties]

    if pfin.is_dir():
        files = list(pfin.glob("*"))
    else:
        files = [pfin]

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

    for batch_lines in tqdm(yield_batches(all_lines, 1000), unit="batch"):
        docs = nlp.pipe(batch_lines, n_process=num_workers)
        for doc in docs:
            for sent in doc.sents:
                for prop in text_properties:
                    if prop == "token":
                        fhs[prop].write(" ".join([getattr(t, "text") for t in sent]) + "\n")
                    else:
                        fhs[prop].write(" ".join([getattr(t, f"{prop}_") for t in sent]) + "\n")

    for fh in fhs.values():
        fh.close()
