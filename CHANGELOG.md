# Changelog

All notable changes to this repository are documented here.

## [Unreleased]

### Added
- Optional v2 LoRA adapter from `cyberviser/glasseye-bbp-v2` and its `GLASSEYE` mirror, with clear errors for unavailable v2 GGUF operations. The default remains v1.

## [0.1.0] - 2026-12-28

### Added
- Initial repository for the GlassEye BBP/VDP model family: `cyberviser/glasseye-bbp-v1` (PEFT LoRA adapter) and its `cyberviser/glasseye-bbp-v1-gguf` Q4_K_M build, plus the identical `GLASSEYE` mirrors.
- README model card with a versions table, intended use as stated on the HF cards, quickstart, hardware notes and license.
- `glasseye_bbp` package: version registry, PEFT adapter loader, llama-cpp-python GGUF loader, Ollama Modelfile writer, and the `glasseye-bbp` CLI (`list`, `info`, `generate`, `download-gguf`, `modelfile`).
- `scripts/generate.py` wrapper and `ollama/Modelfile.v1`.
- Offline pytest suite and GitHub Actions CI (ruff + pytest, Python 3.11-3.13).
- `.gitignore` that excludes `*.gguf`, `*.safetensors`, `*.bin`, `*.pt` and `models/`.
