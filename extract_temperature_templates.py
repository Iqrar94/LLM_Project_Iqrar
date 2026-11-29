"""Make cache/temperature_multi_template.pt (5 prompt templates, -30 to 119 F).

Needs access to Llama-3.1-8B. The file is already in cache/, so this is only needed to rebuild it.

    python extract_temperature_templates.py --rebuild
"""
import argparse
import os
from pathlib import Path

import torch
from tqdm import tqdm

import data

CACHE_PATH = data.CACHE_DIR / "temperature_multi_template.pt"
TEMPLATES = (
    "Today it's {value} degrees Fahrenheit outside",
    "The current temperature is {value} degrees Fahrenheit.",
    "A thermometer reads {value} degrees Fahrenheit.",
    "The weather report says it is {value} degrees Fahrenheit.",
    "It is currently {value} degrees Fahrenheit.",
)


def build_temperature_prompts():
    prompts = []
    labels = []
    for template_id, template in enumerate(TEMPLATES):
        for value in range(-30, 120):
            prompts.append(template.format(value=value))
            labels.append({
                "fahrenheit": float(value),
                "celsius": (value - 32) * 5 / 9,
                "template_id": template_id,
            })
    return prompts, labels


def _extract_batched(model, tokenizer, prompts, batch_size):
    results = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="Extracting prompts"):
        batch_prompts = prompts[start:start + batch_size]
        tokens = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        with model.trace(tokens) as tracer:
            hidden = model.model.layers[data.LAYER].output.clone().save()
            tracer.stop()
        mask = tokens["attention_mask"].to(hidden.device).bool()
        positions = mask.sum(dim=1) - 1
        rows = torch.arange(len(batch_prompts), device=hidden.device)
        last_token = hidden[rows, positions].cpu()
        if last_token.ndim != 2 or last_token.shape[1] != data.D_MODEL:
            raise RuntimeError(
                f"Expected [batch, {data.D_MODEL}] activations, got "
                f"{tuple(last_token.shape)}."
            )
        results.append(last_token)
    activations = torch.cat(results)
    if not torch.isfinite(activations).all():
        raise RuntimeError("Activation extraction produced non-finite values.")
    if not torch.any(activations != 0, dim=1).all():
        raise RuntimeError("Activation extraction produced an all-zero row.")
    return activations


def extract_dataset(cache_path=CACHE_PATH, batch_size=8, rebuild=False):
    prompts, labels = build_temperature_prompts()
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        raise FileExistsError(
            f"Cache already exists: {cache_path}. Use --rebuild to replace it."
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    model, tokenizer = data.load_llm()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    activations = _extract_batched(model, tokenizer, prompts, batch_size)
    del model
    if data.DEVICE == "cuda":
        torch.cuda.empty_cache()

    metadata = {
        "source": "synthetic-temperature-prompts",
        "model_name": data.MODEL_NAME,
        "layer": data.LAYER,
        "activation_width": data.D_MODEL,
        "temperature_min_f": -30,
        "temperature_max_f": 119,
        "n_values": 150,
        "templates": list(TEMPLATES),
        "n_templates": len(TEMPLATES),
        "batch_size": batch_size,
        "activation_dtype": str(activations.dtype),
        "complete": True,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(cache_path.name + ".tmp")
    try:
        torch.save({
            "activations": activations,
            "labels": labels,
            "prompts": prompts,
            "metadata": metadata,
        }, temporary_path)
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Saved {len(activations)} activations to {cache_path}")
    return cache_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=CACHE_PATH)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rebuild", action="store_true", help="replace an existing file")
    a = ap.parse_args()
    extract_dataset(a.out, a.batch_size, a.rebuild)


if __name__ == "__main__":
    main()
