"""GlassEye BBP/VDP: registry and loaders for the cyberviser/glasseye-bbp model family."""

from .registry import (
    BASE_MODEL,
    LATEST,
    VERSIONS,
    BBPVersion,
    adapter_repo_id,
    get_version,
    gguf_filename,
    gguf_repo_id,
    gguf_url,
    list_versions,
    normalize_version,
)

__version__ = "0.1.0"

__all__ = [
    "BASE_MODEL",
    "LATEST",
    "VERSIONS",
    "BBPVersion",
    "__version__",
    "adapter_repo_id",
    "get_version",
    "gguf_filename",
    "gguf_repo_id",
    "gguf_url",
    "list_versions",
    "normalize_version",
]
