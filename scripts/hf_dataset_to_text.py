from pathlib import Path
from typing import Annotated

import typer
from datasets import load_dataset
from tqdm import tqdm
from typer import Argument, Option


def main(
    dataset_name: Annotated[str, Argument(help="Name of the dataset in the HF hub")],
    output_path: Annotated[str, Argument(help="Output txt file path to save the dataset to")],
    text_column: Annotated[str, Option(help="Text column to extract text from")] = "text",
    dataset_config: Annotated[str | None, Option(help="Optional config name of the dataset in the HF hub")] = None,
):
    # Streaming because we don't want to load the whole dataset in memory/on-disk
    ds = load_dataset(dataset_name, dataset_config, streaming=True)

    pfout = Path(output_path).resolve()
    pfout.parent.mkdir(exist_ok=True, parents=True)

    with pfout.open("w", encoding="utf-8") as fhout:
        for _splitname, split_ds in ds.items():
            for sample in tqdm(split_ds):
                text = sample[text_column].strip()
                fhout.write(f"{text}\n")


if __name__ == "__main__":
    typer.run(main)
