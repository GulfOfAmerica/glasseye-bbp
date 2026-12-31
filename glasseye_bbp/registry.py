"""Version registry for the GlassEye BBP/VDP model family.

Every entry maps a short version name to the Hugging Face repositories that
hold its weights. Weights are never stored in this GitHub repo; they are
downloaded from Hugging Face at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

HF_OWNER = "cyberviser"
MIRROR_OWNER = "GLASSEYE"
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
LICENSE = "apache-2.0"
FAMILY = "glasseye-bbp"

NOTES = {
    1: 'GlassEye BBP/VDP v1 (LoRA). Card: authorized HackerOne Bug Bounty (BBP) / Vulnerability Disclosure (VDP) assistant. Init: Hancock pentest v4 LoRA (detection-leaning). Data: glasseye_bbp_v1.jsonl (~3740 samples): scope, reporting, severity, ethical web methodology. 300 steps, train_loss ~0.24, QLoRA, trained on the glasseye RTX 5070 only.',
    2: 'GLASSEYE BBP analyst v2 (LoRA). Continued from glasseye-bbp-v1 with ~600 synthetic scope-verdict examples (fictional programs). Trained locally on an RTX 5070. Used by the GLASSEYE Analyst Demo. No GGUF build is published.',
}


@dataclass(frozen=True)
class BBPVersion:
    """One GlassEye BBP/VDP release: a PEFT LoRA adapter and an optional merged Q4_K_M GGUF."""

    version: int
    adapter_repo: str
    gguf_repo: str | None
    gguf_file: str | None
    base_model: str
    notes: str

    @property
    def name(self) -> str:
        return f"v{self.version}"

    @property
    def adapter_mirror(self) -> str:
        return self.adapter_repo.replace(HF_OWNER + "/", MIRROR_OWNER + "/", 1)

    def require_gguf(self) -> None:
        if not self.gguf_repo or not self.gguf_file:
            raise ValueError(
                f"no GGUF build is published for GlassEye BBP/VDP {self.name}; "
                f"use the adapter backend with {self.name}, or use the v1 GGUF"
            )

    @property
    def gguf_mirror(self) -> str:
        self.require_gguf()
        assert self.gguf_repo is not None
        return self.gguf_repo.replace(HF_OWNER + "/", MIRROR_OWNER + "/", 1)


VERSIONS: dict[str, BBPVersion] = {
    f"v{n}": BBPVersion(
        version=n,
        adapter_repo=f"{HF_OWNER}/glasseye-bbp-v{n}",
        gguf_repo=f"{HF_OWNER}/glasseye-bbp-v{n}-gguf" if n == 1 else None,
        gguf_file=f"glasseye-bbp-v{n}-q4_k_m.gguf" if n == 1 else None,
        base_model=BASE_MODEL,
        notes=NOTES[n],
    )
    for n in sorted(NOTES)
}

# Preserve v1 as the default so existing adapter and GGUF commands keep working.
LATEST = "v1"

_ALIASES = {
    "latest": LATEST,
    "glasseye": LATEST,
    "glasseye-bbp": LATEST,
}


def normalize_version(name: str) -> str:
    """Turn user input such as '1', 'V1', 'v1-gguf' or 'latest' into 'v1'."""
    if not isinstance(name, str):
        raise TypeError(f"version must be a string, got {type(name).__name__}")
    key = name.strip().lower()
    key = key.removeprefix("cyberviser/").removeprefix("glasseye/")
    key = _ALIASES.get(key, key)
    for suffix in ("-gguf", "_gguf"):
        key = key.removesuffix(suffix)
    key = _ALIASES.get(key, key)
    if key.isdigit():
        key = "v" + key
    key = key.removeprefix("glasseye-bbp-")
    if key not in VERSIONS:
        raise ValueError(
            f"unknown GlassEye BBP/VDP version {name!r}; choose one of {', '.join(VERSIONS)} (or 'latest')"
        )
    return key


def get_version(name: str = LATEST) -> BBPVersion:
    """Look up a version by name."""
    return VERSIONS[normalize_version(name)]


def list_versions() -> list[BBPVersion]:
    """All versions, oldest first."""
    return [VERSIONS[k] for k in sorted(VERSIONS, key=lambda k: VERSIONS[k].version)]


def adapter_repo_id(name: str, mirror: bool = False) -> str:
    v = get_version(name)
    return v.adapter_mirror if mirror else v.adapter_repo


def gguf_repo_id(name: str, mirror: bool = False) -> str:
    v = get_version(name)
    v.require_gguf()
    assert v.gguf_repo is not None
    return v.gguf_mirror if mirror else v.gguf_repo


def gguf_filename(name: str) -> str:
    v = get_version(name)
    v.require_gguf()
    assert v.gguf_file is not None
    return v.gguf_file


def gguf_url(name: str, mirror: bool = False) -> str:
    return f"https://huggingface.co/{gguf_repo_id(name, mirror)}/resolve/main/{gguf_filename(name)}"
