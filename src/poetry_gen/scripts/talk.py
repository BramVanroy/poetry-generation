from typing import Annotated

import torch
import typer
from transformers import Conversation, pipeline
from typer import Argument, Option


try:
    from flash_attn import flash_attn_func

    FLASH_ATTN_AVAILABLE = True
except (ImportError, AttributeError):
    FLASH_ATTN_AVAILABLE = False

app = typer.Typer()


@app.command()
def talk(
    model_name: Annotated[
        str,
        Argument(help="the model name to use from HuggingFace's model hub (e.g. 'BramVanroy/Llama-2-13b-chat-dutch')"),
    ],
    load_in_8bit: Annotated[bool, Option(help="whether to load the model in 8 bit precision")] = False,
    load_in_4bit: Annotated[bool, Option(help="whether to load the model in 4 bit precision")] = False,
    use_flash_attention_2: Annotated[
        bool, Option(help="whether to use flash-attention 2 (`pip install flash-attn --no-build-isolation`)")
    ] = True,
    torch_dtype: Annotated[str, Option(help="torch data type to use when loading the model")] = "auto",
):
    """
    Interactive playground forr querying model's that are available on HuggingFace's model hub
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

    chatbot = pipeline("conversational", model=model_name, model_kwargs=model_kwargs, device_map="auto")
    chatbot.tokenizer.pad_token_id = chatbot.tokenizer.eos_token_id

    while (system_message := input("System message ('q' to quit): ")) != "q":
        start_messages = [
            {"role": "system", "content": system_message},
        ]
        conversation = Conversation(start_messages)
        while (user_input := input("User ('r' to reset): ")) != "r":
            conversation.add_user_input(user_input)
            conversation = chatbot(conversation)
            response = conversation.messages[-1]["content"]
            print("Assistant:", response)
