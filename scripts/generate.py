#!/usr/bin/env python3
"""Convenience wrapper: python scripts/generate.py --prompt "..." [-v v6] [--backend gguf]."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glasseye_bbp.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        argv = ["generate", *argv]
    raise SystemExit(main(argv))
