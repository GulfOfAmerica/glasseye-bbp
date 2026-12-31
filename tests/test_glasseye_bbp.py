"""Offline tests: no weights are downloaded and no heavy ML packages are needed."""

import subprocess
import sys
from pathlib import Path

import pytest

from glasseye_bbp import cli, loaders
from glasseye_bbp.registry import (
    BASE_MODEL,
    LATEST,
    VERSIONS,
    adapter_repo_id,
    get_version,
    gguf_filename,
    gguf_repo_id,
    gguf_url,
    list_versions,
    normalize_version,
)

ROOT = Path(__file__).resolve().parents[1]


def test_versions_registered():
    assert sorted(VERSIONS) == ["v1", "v2"]
    assert LATEST == "v1"
    assert [v.version for v in list_versions()] == [1, 2]


@pytest.mark.parametrize("n", [1])
def test_repo_ids_and_filenames(n):
    v = get_version(f"v{n}")
    assert v.adapter_repo == f"cyberviser/glasseye-bbp-v{n}"
    assert v.gguf_repo == f"cyberviser/glasseye-bbp-v{n}-gguf"
    assert v.gguf_file == f"glasseye-bbp-v{n}-q4_k_m.gguf"
    assert v.base_model == BASE_MODEL == "mistralai/Mistral-7B-Instruct-v0.3"
    assert adapter_repo_id(f"v{n}", mirror=True) == f"GLASSEYE/glasseye-bbp-v{n}"
    assert gguf_repo_id(f"v{n}", mirror=True) == f"GLASSEYE/glasseye-bbp-v{n}-gguf"
    assert gguf_url(f"v{n}") == (
        f"https://huggingface.co/cyberviser/glasseye-bbp-v{n}-gguf/resolve/main/glasseye-bbp-v{n}-q4_k_m.gguf"
    )
    assert gguf_filename(f"v{n}").endswith(".gguf")
    assert v.notes


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("v1", "v1"), ("V1", "v1"), ("1", "v1"), (" v1 ", "v1"),
        ("v1-gguf", "v1"), ("v1_gguf", "v1"), ("glasseye-bbp-v1", "v1"),
        ("cyberviser/glasseye-bbp-v1", "v1"), ("GLASSEYE/glasseye-bbp-v1-gguf", "v1"),
        ("latest", "v1"), ("glasseye", "v1"), ("glasseye-bbp", "v1"),
    ],
)
def test_normalize_version(raw, expected):
    assert normalize_version(raw) == expected


@pytest.mark.parametrize("bad", ["v0", "v3", "foo", "", "v1-awq"])
def test_unknown_version_rejected(bad):
    with pytest.raises(ValueError):
        normalize_version(bad)


def test_normalize_type_error():
    with pytest.raises(TypeError):
        normalize_version(6)


def test_notes_come_from_card():
    assert get_version("v1").notes


def test_parser_defaults():
    args = cli.build_parser().parse_args(["generate", "--prompt", "scope"])
    assert args.model_version == "v1"
    assert args.backend == "adapter"
    assert args.max_new_tokens == 256
    assert not args.load_in_4bit


def test_parser_options():
    args = cli.build_parser().parse_args(
        ["generate", "-p", "x", "-v", "v1", "-b", "gguf", "--4bit", "--seed", "7", "--n-gpu-layers", "10"]
    )
    assert (args.model_version, args.backend, args.load_in_4bit, args.seed, args.n_gpu_layers) == (
        "v1", "gguf", True, 7, 10,
    )


def test_parser_requires_prompt():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["generate"])


def test_cli_list(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "cyberviser/glasseye-bbp-v1" in out
    assert "glasseye-bbp-v1-q4_k_m.gguf" in out
    assert "GLASSEYE/glasseye-bbp-v1" in out


def test_cli_info_bad_version(capsys):
    assert cli.main(["info", "v9"]) == 2
    assert "unknown GlassEye BBP/VDP version" in capsys.readouterr().err


def test_cli_no_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "usage" in capsys.readouterr().out


def test_cli_generate_adapter_uses_mocked_loader(monkeypatch, capsys):
    calls = {}

    def fake_load(v, load_in_4bit=False, device=None, mirror=False):
        calls["load"] = (v.name, load_in_4bit, device, mirror)
        return "MODEL", "TOK"

    def fake_gen(model, tok, prompt, system, max_new, temp, top_p, seed):
        calls["gen"] = (model, tok, prompt, system, max_new, temp, top_p, seed)
        return "an answer"

    monkeypatch.setattr(loaders, "load_adapter", fake_load)
    monkeypatch.setattr(loaders, "generate_adapter", fake_gen)
    rc = cli.main(["generate", "-v", "1", "-p", "Summarize the scope of this program", "--4bit", "--seed", "1"])
    assert rc == 0
    assert calls["load"] == ("v1", True, None, False)
    assert calls["gen"][2] == "Summarize the scope of this program"
    assert capsys.readouterr().out.strip() == "an answer"


def test_cli_generate_gguf_uses_mocked_loader(monkeypatch, capsys):
    calls = {}

    def fake_dl(v, mirror=False):
        calls["dl"] = (v.name, mirror)
        return "/fake/model.gguf"

    def fake_load(path, n_ctx=4096, n_gpu_layers=-1, seed=None):
        calls["load"] = (path, n_ctx, n_gpu_layers, seed)
        return "LLM"

    monkeypatch.setattr(loaders, "download_gguf", fake_dl)
    monkeypatch.setattr(loaders, "load_gguf", fake_load)
    monkeypatch.setattr(loaders, "generate_gguf", lambda llm, *a: f"gguf says {llm}")
    rc = cli.main(["generate", "-v", "v1-gguf", "-b", "gguf", "-p", "scope question", "--mirror"])
    assert rc == 0
    assert calls["dl"] == ("v1", True)
    assert calls["load"][0] == "/fake/model.gguf"
    assert "gguf says LLM" in capsys.readouterr().out


def test_cli_rejects_zero_tokens():
    with pytest.raises(SystemExit):
        cli.main(["generate", "-p", "x", "--max-new-tokens", "0"])


def test_modelfile_text_and_cli(tmp_path, capsys):
    text = loaders.modelfile_text("v1")
    assert "FROM ./glasseye-bbp-v1-q4_k_m.gguf" in text
    assert "ollama create glasseye-bbp-v1" in text
    assert "FROM /models/custom.gguf" in loaders.modelfile_text("v1", "/models/custom.gguf")
    out = tmp_path / "Modelfile.v1"
    assert cli.main(["modelfile", "v1", "-o", str(out)]) == 0
    assert "FROM ./glasseye-bbp-v1-q4_k_m.gguf" in out.read_text()
    assert cli.main(["modelfile", "v1", "-o", "-"]) == 0
    assert "glasseye-bbp-v1-q4_k_m.gguf" in capsys.readouterr().out


def test_download_gguf_builds_right_request(monkeypatch):
    seen = {}

    class FakeHub:
        @staticmethod
        def hf_hub_download(repo_id, filename, local_dir=None):
            seen.update(repo_id=repo_id, filename=filename, local_dir=local_dir)
            return f"/cache/{filename}"

    monkeypatch.setitem(sys.modules, "huggingface_hub", FakeHub)
    assert loaders.download_gguf("v1") == "/cache/glasseye-bbp-v1-q4_k_m.gguf"
    assert seen == {
        "repo_id": "cyberviser/glasseye-bbp-v1-gguf",
        "filename": "glasseye-bbp-v1-q4_k_m.gguf",
        "local_dir": None,
    }
    loaders.download_gguf("v1", mirror=True, local_dir="models")
    assert seen["repo_id"] == "GLASSEYE/glasseye-bbp-v1-gguf"
    assert seen["local_dir"] == "models"


def test_build_messages():
    assert loaders.build_messages("hi") == [{"role": "user", "content": "hi"}]
    assert loaders.build_messages("hi", "sys")[0] == {"role": "system", "content": "sys"}


def test_script_wrapper_help():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate.py"), "--help"],
        check=False, capture_output=True, text=True, cwd=ROOT,
    )
    assert r.returncode == 0
    assert "--prompt" in r.stdout


def test_committed_modelfiles_match_registry():
    mf = ROOT / "ollama" / "Modelfile.v1"
    assert mf.exists()
    assert "FROM ./glasseye-bbp-v1-q4_k_m.gguf" in mf.read_text()


def test_gitignore_excludes_weights():
    gi = (ROOT / ".gitignore").read_text().splitlines()
    for pat in ("*.gguf", "*.safetensors", "*.bin", "models/"):
        assert pat in gi


def test_no_weights_committed():
    for p in ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        assert p.suffix not in {".gguf", ".safetensors", ".bin", ".pt", ".pth"}, p
