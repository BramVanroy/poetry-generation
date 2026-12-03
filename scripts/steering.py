"""Steering LLM generation using Sparse AutoEncoders (SAEs).

References:
- Scaling Monosemanticity: https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- Sparse autoencoders find highly interpretable features in language models: https://openreview.net/pdf?id=F76bwRSLeK
- Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2: https://arxiv.org/abs/2408.05147
- Scaling and evaluating sparse autoencoders: https://arxiv.org/abs/2406.04093
"""

import functools

import safetensors
import torch
from huggingface_hub import hf_hub_download
from nnsight import LanguageModel


def rgetattr(obj, dotted: str):
    # Recursive getattr for dotted paths
    return functools.reduce(getattr, dotted.split("."), obj)


def load_saes(cfg, device: str):
    """Load steering vectors from SAEs and prepare steering components."""
    features = cfg.get("features") or []
    if len(features) == 0:
        print("No features specified, returning empty steering components.")
        return []

    steering_components = []
    reduced_strengths = bool(cfg.get("reduced_strengths", False))

    for layer_idx, feature_idx, *rest in features:
        strength = float(rest[0]) if len(rest) > 0 else 0.0

        # If strengths are in "reduced" form, scale them (your convention)
        if reduced_strengths:
            strength *= layer_idx

        sae_filename = cfg["sae_filename_template"].format(layer_idx)
        file_path = hf_hub_download(
            repo_id=cfg["sae_path"],
            filename=sae_filename,
        )

        # Expecting a torch-saved dict with key "decoder.weight"
        if file_path.endswith(".safetensors"):
            sae = safetensors.torch.load_file(file_path, device="cpu")
        else:
            sae = torch.load(file_path, map_location="cpu")

        dec_w = sae[cfg["decoder_weights_key"]]
        feat_dim = cfg.get("feature_dim_idx", 1)
        vec = dec_w.select(dim=feat_dim, index=feature_idx).to(device=device, non_blocking=True)
        vec = vec / (vec.norm() + 1e-8)

        steering_components.append(
            {"layer": int(layer_idx), "feature": int(feature_idx), "strength": float(strength), "vector": vec}
        )
        del sae

    return steering_components


def generate_with_sae_steering(
    llm: LanguageModel,
    user_text: str,
    steering_components,
    max_new_tokens: int = 80,
    temperature: float = 0.7,  # Currently only greedy implemented
    repetition_penalty: float = 1.1,
    # TODO: make a dict of common architectures so this can be "auto"?
    model_layers_key: str = "transformer.h",  # gpt2 default; change for other models
    layer_output_key: str = "mlp.c_proj",  # gpt2 default
):
    """
    mode="add": resid += strength * v
    mode="clamp": pushes resid along v by (approximately) 'strength' in projection space
    """
    input_ids = llm.tokenizer(user_text, return_tensors="pt").to(llm.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
    }

    # NNsight pattern: generate() then invoke(prompt) to run, then invoke() to collect output.
    # Use tracer.all() to apply the intervention at each generation step.
    with llm.generate(**gen_kwargs) as tracer:
        # nnsight fails when these two contexts are merged into one `with` statement.
        with tracer.invoke(input_ids):  # noqa: SIM117
            with tracer.all():
                for sc in steering_components:
                    layer = sc["layer"]
                    try:
                        model_layers = rgetattr(tracer.model, model_layers_key)
                    except AttributeError as err:
                        raise ValueError(
                            f"Invalid model_layers_key '{model_layers_key}' in model {llm._model}"
                        ) from err
                    try:
                        target_module = rgetattr(model_layers[layer], layer_output_key)
                    except AttributeError as err:
                        raise ValueError(
                            f"Invalid layer_output_key '{layer_output_key}' in layer {layer}: {model_layers[layer]}"
                        ) from err

                    try:
                        # This is the output for the new token that is being generated, so shape [1, 1, hidden_dim]
                        resid = target_module.output  # [1, 1, hidden_dim]: activations at the target layer
                    except AttributeError as err:
                        raise ValueError(f"Target module at layer {layer} does not have 'output' attribute.") from err

                    print(resid.size())
                    strength = float(sc["strength"])
                    # [hidden_dim]: the SAE feature direction
                    v = sc["vector"].to(llm._model.device, dtype=tracer.model.dtype)

                    # [1, 1, hidden_dim]: steering vector broadcasted to match activations
                    v_exp = v.view(1, 1, -1).expand_as(resid)
                    resid += strength * v_exp

        with tracer.invoke():
            out_ids = llm.generator.output.save()

    out_ids = out_ids[0]
    return llm.tokenizer.decode(out_ids[input_ids.input_ids.shape[-1] :], skip_special_tokens=True)


def main():
    # Top activations of `cat` feature in GPT2 small
    # https://www.neuronpedia.org/gpt2-small/5-res_post_32k-oai/23399
    # SORT OF WORKS!
    cfg = {
        "llm_name": "openai-community/gpt2",
        "sae_path": "jbloom/GPT2-Small-OAI-v5-32k-resid-post-SAEs",
        "sae_filename_template": "v5_32k_layer_{}.pt/sae_weights.safetensors",
        "decoder_weights_key": "W_dec",
        "reduced_strengths": True,
        "features": [
            # [layer_idx, feature_idx, strength]
            [5, 23399, 7.0],
        ],
        "feature_dim_idx": 0,
        "model_layers_key": "transformer.h",
        "layer_output_key": "mlp.c_proj",  # for GPT2
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    llm = LanguageModel(cfg["llm_name"], device_map=device, dispatch=True, dtype=torch.float32)

    steering_components = load_saes(cfg, device=device)

    prompt = "Let me tell you a story about"

    print(
        generate_with_sae_steering(
            llm,
            prompt,
            steering_components,
            model_layers_key=cfg["model_layers_key"],
            layer_output_key=cfg["layer_output_key"],
            max_new_tokens=100,
        ),
    )


if __name__ == "__main__":
    main()
