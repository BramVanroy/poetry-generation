from typing import Literal, Annotated

import typer
from datasets import load_dataset
from typer import Option, Argument

from poetry_gen.ngrammer import Ngrammer

app = typer.Typer()


@app.command()
def build_lm(
    hf_dataset: Annotated[
        str,
        Argument(help="name of the HuggingFace dataset to use for creating the LM"),
    ],
        hf_dataset_config: Annotated[
            str,
            Argument(help="name of the HuggingFace dataset to use for creating the LM"),
        ],
    save_to: Annotated[
        str,
        Argument(help="which JSON file to save the language model to"),
    ],
    hf_dataset_column: Annotated[
        str,
        Option(help="name of the column in the Hugging Face dataset to use for creating the LM"),
    ] = None,
    property: Annotated[
        Literal["token", "pos", "dep", "lemma"],
        Option(help="property to use for the n-gram model (simply token-based, or pos, dep, lemma)"),
    ] = "token",
    spacy_model: Annotated[
            str,
            Option(help="spaCy model used for the linguistic annotations"),
        ] = "en_core_web_sm",
    num_workers : Annotated[
        int,
        Option(help="property to use for the n-gram model"),
    ] = 1,
):
    dataset = load_dataset(hf_dataset, )
    ngrammer = Ngrammer(property, spacy_model=spacy_model)
    lm = ngrammer.build_lm(num_workers=num_workers, save_to="")
