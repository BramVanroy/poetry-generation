import importlib
from typing import Annotated

import torch
import typer
from transformers import pipeline
from typer import Argument, Option


# Check if flash_attn is available
if importlib.util.find_spec("flash_attn"):
    FLASH_ATTN_AVAILABLE = True
else:
    FLASH_ATTN_AVAILABLE = False


app = typer.Typer()


@app.command()
def talk(
    model_name: Annotated[
        str,
        Argument(help="the model name to use from HuggingFace's model hub (e.g. 'BramVanroy/GEITje-7B-ultra')"),
    ],
    load_in_8bit: Annotated[bool, Option(help="whether to load the model in 8 bit precision")] = False,
    load_in_4bit: Annotated[bool, Option(help="whether to load the model in 4 bit precision")] = False,
    use_flash_attention_2: Annotated[
        bool, Option(help="whether to use flash-attention 2 (`pip install flash-attn --no-build-isolation`)")
    ] = True,
    torch_dtype: Annotated[str, Option(help="torch data type to use when loading the model")] = "auto",
    max_new_tokens: Annotated[int, Option(help="maximum number of tokens to generate at each response")] = 100,
):
    """
    Interactive playground for querying models that are available on HuggingFace's model hub
    """
    if not FLASH_ATTN_AVAILABLE:
        use_flash_attention_2 = False

    try:
        torch_dtype = getattr(torch, torch_dtype)
    except AttributeError:
        if torch_dtype != "auto":
            raise ValueError("'torch_dtype' must be auto or importable from torch as a data type.")

    model_kwargs = {
        "load_in_8bit": load_in_8bit,
        "load_in_4bit": load_in_4bit,
        "torch_dtype": torch_dtype,
    }

    if use_flash_attention_2:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    chatbot = pipeline("text-generation", model=model_name, model_kwargs=model_kwargs, device_map="auto")
    chatbot.tokenizer.pad_token_id = chatbot.tokenizer.eos_token_id

    while (system_message := input("System message ('q' to quit): ")) != "q":
        conversation = [
            {"role": "system", "content": system_message},
        ]
        while (user_input := input("User ('r' to reset): ")) != "r":
            conversation.append({"role": "user", "content": user_input})
            response = chatbot(conversation, max_new_tokens=max_new_tokens)
            response = response[0]["generated_text"][-1]["content"]
            print("Assistant:", response)
            conversation.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    typer.run(talk)
