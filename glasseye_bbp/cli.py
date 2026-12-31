"""Command-line interface: `glasseye-bbp`."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .registry import LATEST, get_version, list_versions


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="glasseye-bbp",
        description="Run the GlassEye BBP/VDP LoRA adapters (v1, v2) and the v1 Q4_K_M GGUF build.",
    )
    p.add_argument("--version", action="version", version=f"glasseye-bbp {__version__}")
    sub = p.add_subparsers(dest="command")

    sub.add_parser("list", help="list all versions and their Hugging Face repos")

    info = sub.add_parser("info", help="show one version")
    info.add_argument("model_version", nargs="?", default=LATEST)

    gen = sub.add_parser("generate", help="generate text with one version")
    gen.add_argument("-v", "--model-version", default=LATEST, help="v1, v2 or latest (default: v1)")
    gen.add_argument("-p", "--prompt", required=True)
    gen.add_argument("-s", "--system", default=None)
    gen.add_argument(
        "-b", "--backend", choices=["adapter", "gguf"], default="adapter",
        help="adapter = base model + PEFT LoRA; gguf = llama-cpp-python on the Q4_K_M file",
    )
    gen.add_argument("--max-new-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-p", type=float, default=0.95)
    gen.add_argument("--seed", type=int, default=None)
    gen.add_argument("--device", default=None, help="adapter backend: cuda or cpu (default: auto)")
    gen.add_argument("--4bit", dest="load_in_4bit", action="store_true",
                     help="adapter backend: load the 7B base in 4-bit (needs bitsandbytes)")
    gen.add_argument("--n-gpu-layers", type=int, default=-1, help="gguf backend: layers on GPU (-1 = all)")
    gen.add_argument("--n-ctx", type=int, default=4096, help="gguf backend: context size")
    gen.add_argument("--mirror", action="store_true", help="download from the GLASSEYE mirror instead")

    dl = sub.add_parser("download-gguf", help="download a version's Q4_K_M GGUF from Hugging Face")
    dl.add_argument("model_version", nargs="?", default=LATEST)
    dl.add_argument("--dir", default=None, help="target directory (default: HF cache)")
    dl.add_argument("--mirror", action="store_true")

    mf = sub.add_parser("modelfile", help="write an Ollama Modelfile for a version's GGUF")
    mf.add_argument("model_version", nargs="?", default=LATEST)
    mf.add_argument("--gguf", default=None, help="path to the GGUF (default: ./<gguf filename>)")
    mf.add_argument("-o", "--out", default=None, help="output path (default: Modelfile.<version>); '-' prints")
    return p


def _print_version(v) -> None:
    print(f"{v.name}: {v.notes}")
    print(f"  adapter: https://huggingface.co/{v.adapter_repo}  (base {v.base_model})")
    if v.gguf_repo:
        print(f"  gguf:    https://huggingface.co/{v.gguf_repo}  ({v.gguf_file})")
        print(f"  mirrors: https://huggingface.co/{v.adapter_mirror} , https://huggingface.co/{v.gguf_mirror}")
    else:
        print("  gguf:    not published")
        print(f"  mirrors: https://huggingface.co/{v.adapter_mirror}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "list":
            for v in list_versions():
                _print_version(v)
            return 0
        if args.command == "info":
            _print_version(get_version(args.model_version))
            return 0
        if args.command == "download-gguf":
            from .loaders import download_gguf

            print(download_gguf(args.model_version, mirror=args.mirror, local_dir=args.dir))
            return 0
        if args.command == "modelfile":
            from .loaders import modelfile_text, write_modelfile

            v = get_version(args.model_version)
            if args.out == "-":
                sys.stdout.write(modelfile_text(v, args.gguf))
            else:
                print(write_modelfile(v.name, args.gguf, args.out))
            return 0
        if args.command == "generate":
            from . import loaders

            v = get_version(args.model_version)
            if args.max_new_tokens < 1:
                parser.error("--max-new-tokens must be >= 1")
            if args.backend == "adapter":
                model, tok = loaders.load_adapter(
                    v, load_in_4bit=args.load_in_4bit, device=args.device, mirror=args.mirror
                )
                text = loaders.generate_adapter(
                    model, tok, args.prompt, args.system, args.max_new_tokens,
                    args.temperature, args.top_p, args.seed,
                )
            else:
                path = loaders.download_gguf(v, mirror=args.mirror)
                llm = loaders.load_gguf(path, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers, seed=args.seed)
                text = loaders.generate_gguf(
                    llm, args.prompt, args.system, args.max_new_tokens, args.temperature, args.top_p
                )
            print(text)
            return 0
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ImportError as e:
        print(f"error: missing dependency: {e}. See requirements.txt.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
