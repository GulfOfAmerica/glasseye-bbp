"""Runtime loaders.

Heavy dependencies (torch, transformers, peft, llama_cpp) are imported lazily so
the registry and CLI help work without them.
"""

from __future__ import annotations

import os
from typing import Any

from .registry import BBPVersion, get_version


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_messages(prompt: str, system: str | None = None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def load_adapter(
    version: str | BBPVersion,
    load_in_4bit: bool = False,
    device: str | None = None,
    dtype: str = "bfloat16",
    mirror: bool = False,
) -> tuple[Any, Any]:
    """Load the base model and apply the GlassEye BBP/VDP LoRA adapter for `version`.

    Returns ``(model, tokenizer)``. The tokenizer comes from the adapter repo,
    which ships the Mistral chat template.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    v = version if isinstance(version, BBPVersion) else get_version(version)
    adapter_repo = v.adapter_mirror if mirror else v.adapter_repo
    device = device or default_device()

    kwargs: dict[str, Any] = {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["dtype"] = getattr(torch, dtype)

    base = AutoModelForCausalLM.from_pretrained(v.base_model, **kwargs)
    model = PeftModel.from_pretrained(base, adapter_repo)
    if not load_in_4bit:
        model = model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(adapter_repo)
    return model, tokenizer


def generate_adapter(
    model: Any,
    tokenizer: Any,
    prompt: str,
    system: str | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int | None = None,
) -> str:
    import torch

    if seed is not None:
        torch.manual_seed(seed)
    inputs = tokenizer.apply_chat_template(
        build_messages(prompt, system),
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    do_sample = temperature > 0
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def download_gguf(
    version: str | BBPVersion, mirror: bool = False, local_dir: str | None = None
) -> str:
    """Download the Q4_K_M GGUF for `version` from Hugging Face; return its local path."""
    v = version if isinstance(version, BBPVersion) else get_version(version)
    v.require_gguf()
    assert v.gguf_repo is not None and v.gguf_file is not None
    from huggingface_hub import hf_hub_download

    repo = v.gguf_mirror if mirror else v.gguf_repo
    return hf_hub_download(repo_id=repo, filename=v.gguf_file, local_dir=local_dir)


def load_gguf(path: str, n_ctx: int = 4096, n_gpu_layers: int = -1, seed: int | None = None) -> Any:
    """Load a GGUF with llama-cpp-python. `n_gpu_layers=-1` offloads everything to the GPU."""
    from llama_cpp import Llama

    kwargs: dict[str, Any] = {
        "model_path": path,
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "verbose": False,
    }
    if seed is not None:
        kwargs["seed"] = seed
    return Llama(**kwargs)


def generate_gguf(
    llm: Any,
    prompt: str,
    system: str | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> str:
    out = llm.create_chat_completion(
        messages=build_messages(prompt, system),
        max_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    return out["choices"][0]["message"]["content"].strip()


def modelfile_text(version: str | BBPVersion, gguf_path: str | None = None) -> str:
    """Ollama Modelfile for a version. Defaults to the downloaded GGUF filename."""
    v = version if isinstance(version, BBPVersion) else get_version(version)
    v.require_gguf()
    src = gguf_path or f"./{v.gguf_file}"
    return (
        f"# GlassEye BBP/VDP {v.name} (Q4_K_M), from https://huggingface.co/{v.gguf_repo}\n"
        f"# Create with: ollama create glasseye-bbp-{v.name} -f Modelfile.{v.name}\n"
        f"FROM {src}\n"
        "PARAMETER temperature 0.8\n"
        "PARAMETER top_p 0.95\n"
    )


def write_modelfile(version: str, gguf_path: str | None, out: str | None = None) -> str:
    v = get_version(version)
    out = out or f"Modelfile.{v.name}"
    text = modelfile_text(v, gguf_path)
    with open(out, "w") as f:
        f.write(text)
    return os.path.abspath(out)
