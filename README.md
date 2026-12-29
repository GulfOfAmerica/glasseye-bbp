# GlassEye BBP/VDP

GlassEye BBP/VDP is a security assistant by Johnny Watters (0ai-Cyberviser / 0AI / GLASSEYE). Its model card describes it as an "authorized **HackerOne Bug Bounty (BBP)** / **Vulnerability Disclosure (VDP)** assistant". It is a LoRA adapter fine-tuned on top of [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), plus a merged Q4_K_M GGUF build of that adapter.

This repository holds the code and docs for the family. **The weights stay on Hugging Face** and are downloaded at runtime.

- Model (adapter): https://huggingface.co/cyberviser/glasseye-bbp-v1
- GGUF build: https://huggingface.co/cyberviser/glasseye-bbp-v1-gguf
- Mirrors: both repositories also exist under the [`GLASSEYE`](https://huggingface.co/GLASSEYE) Hugging Face organization, with identical files: [GLASSEYE/glasseye-bbp-v1](https://huggingface.co/GLASSEYE/glasseye-bbp-v1) and [GLASSEYE/glasseye-bbp-v1-gguf](https://huggingface.co/GLASSEYE/glasseye-bbp-v1-gguf). The CLI can download from the mirrors with `--mirror`.

## Versions

| Version | Hugging Face | Type | Base model | Notes (from the HF model card) |
|---|---|---|---|---|
| v1 | [cyberviser/glasseye-bbp-v1](https://huggingface.co/cyberviser/glasseye-bbp-v1) | PEFT LoRA adapter (r=16, alpha=32) | mistralai/Mistral-7B-Instruct-v0.3 | "GlassEye BBP/VDP v1 (LoRA)". Init: Hancock pentest v4 LoRA (detection-leaning). Data: `glasseye_bbp_v1.jsonl` (~3740 samples): scope, reporting, severity, ethical web methodology. 300 steps, train_loss ~0.24, QLoRA. Hardware: glasseye NVIDIA RTX 5070 only (no cloud GPUs). |
| v1-gguf | [cyberviser/glasseye-bbp-v1-gguf](https://huggingface.co/cyberviser/glasseye-bbp-v1-gguf) | GGUF, Q4_K_M, 4.37 GB (`glasseye-bbp-v1-q4_k_m.gguf`) | merged v1 adapter on Mistral-7B-Instruct-v0.3 | "GlassEye BBP/VDP v1 GGUF (Q4_K_M)". Card: "Local RTX 5070 quant. Companion LoRA: cyberviser/glasseye-bbp-v1". |

What the files show:
- `adapter_config.json`: `peft_type: LORA`, `r: 16`, `lora_alpha: 32`, `lora_dropout: 0.05`, `task_type: CAUSAL_LM`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`, with PEFT 0.18.1 (trained with Unsloth, per `auto_mapping.unsloth_fixed`).
- `adapter_model.safetensors` is 83.9 MB and holds 448 BF16 tensors.
- The adapter repo also ships the tokenizer (`tokenizer.json`, `tokenizer_config.json`) and the Mistral chat template (`chat_template.jinja`).
- The GGUF repo holds one `Q4_K_M` file of 4,372,815,488 bytes (about 4.37 GB). Its metadata reports architecture `llama`, 7,248,023,552 parameters and a context length of 32768, and it carries the Mistral chat template.
- The GLASSEYE mirrors have the same adapter weights and the same GGUF file (matching SHA-256) as the cyberviser repositories.

## Intended use

From the v1 model card, quoted as written:

> **Intended use**
> In-scope HackerOne program workflows: policy/scope, report writing, severity rationale, remediation. Not for unauthorized testing or exploit dump recipes.

Only use the model within the scope and rules of programs you are authorized to test. The model can be wrong; check its output, including any scope or severity statements, against the program's own policy.

Not documented on the HF cards: evaluation benchmarks, the contents of the training dataset beyond the short description above, the other training hyperparameters, and a system prompt.

## Quickstart

```bash
git clone https://github.com/GulfOfAmerica/glasseye-bbp.git
cd glasseye-bbp
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

List the versions:

```bash
glasseye-bbp list
glasseye-bbp info v1
```

### Adapter (base model + LoRA) with Transformers and PEFT

```bash
glasseye-bbp generate --prompt "What should a good vulnerability report include?"
# base loaded in 4-bit
glasseye-bbp generate -v v1 --4bit --prompt "Explain how to write a severity rationale for a report"
```

`--4bit` needs `pip install bitsandbytes`. The base model `mistralai/Mistral-7B-Instruct-v0.3` may require accepting its terms on Hugging Face and logging in with `hf auth login`.

Equivalent Python:

```python
from glasseye_bbp.loaders import load_adapter, generate_adapter

model, tok = load_adapter("v1", load_in_4bit=True)
print(generate_adapter(model, tok, "What should a good vulnerability report include?"))
```

### GGUF with llama.cpp / llama-cpp-python

```bash
pip install -r requirements-gguf.txt   # see the file for CUDA build flags
glasseye-bbp download-gguf v1          # prints the local path
glasseye-bbp generate -v v1 --backend gguf --prompt "What should a good vulnerability report include?"

# or with the llama.cpp CLI directly
llama-cli -m glasseye-bbp-v1-q4_k_m.gguf -p "[INST] What should a good vulnerability report include? [/INST]"
```

### GGUF with Ollama

```bash
glasseye-bbp download-gguf v1 --dir .
glasseye-bbp modelfile v1              # writes Modelfile.v1 (FROM ./glasseye-bbp-v1-q4_k_m.gguf)
ollama create glasseye-bbp-v1 -f Modelfile.v1
ollama run glasseye-bbp-v1 "What should a good vulnerability report include?"
```

A ready-made file is in [`ollama/`](ollama/).

## Hardware notes (RTX 5070, 12 GB, Kali WSL2)

- **GGUF Q4_K_M (about 4.4 GB)** fits easily in 12 GB of VRAM, with room for context. This is the simplest way to run GlassEye BBP on the 5070.
- **Adapter on the BF16 base:** Mistral-7B in BF16 is about 14.5 GB of weights, which is more than 12 GB, so it will not fit on the GPU alone. Use `--4bit` (bitsandbytes), or run on CPU with `--device cpu` (slower).
- Always activate the venv first (`source .venv/bin/activate`). Kali blocks `pip` outside a venv.
- The RTX 5070 is a Blackwell card, so use a recent PyTorch build with CUDA 12.8 or newer (the default `torch` wheels from pip work).

## Development

```bash
pip install -e . pytest ruff
ruff check .
pytest -q
```

The tests run offline. They check the version registry, argument parsing, and the HF repo ids and filenames, and they use mocked loaders, so no weights are downloaded.

## License

Apache-2.0, matching the `license: apache-2.0` declared on both GlassEye BBP repositories on Hugging Face (and on their GLASSEYE mirrors). The base model has its own license on its Hugging Face page.
