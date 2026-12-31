"""Offline tests for the adapter-only v2 release."""

import sys

import pytest

from glasseye_bbp import cli, loaders
from glasseye_bbp.registry import adapter_repo_id, get_version, gguf_filename, gguf_repo_id, gguf_url


@pytest.mark.parametrize("name", ["v2", "2", "cyberviser/glasseye-bbp-v2", "GLASSEYE/glasseye-bbp-v2"])
def test_v2_registry(name):
    v = get_version(name)
    assert v.name == "v2"
    assert adapter_repo_id(name) == "cyberviser/glasseye-bbp-v2"
    assert adapter_repo_id(name, mirror=True) == "GLASSEYE/glasseye-bbp-v2"
    assert v.gguf_repo is None
    assert v.gguf_file is None


def test_v2_info(capsys):
    assert cli.main(["info", "v2"]) == 0
    out = capsys.readouterr().out
    assert "cyberviser/glasseye-bbp-v2" in out
    assert "GLASSEYE/glasseye-bbp-v2" in out
    assert "not published" in out
    assert "glasseye-bbp-v2-gguf" not in out


@pytest.mark.parametrize("call", [gguf_repo_id, gguf_filename, gguf_url, loaders.download_gguf, loaders.modelfile_text])
def test_v2_gguf_helpers_reject(call, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ValueError, match="no GGUF build is published"):
        call("v2")


@pytest.mark.parametrize("args", [
    ["download-gguf", "v2"],
    ["download-gguf", "v2", "--mirror"],
    ["generate", "-v", "v2", "--backend", "gguf", "-p", "scope"],
])
def test_v2_gguf_cli_rejects(args, capsys):
    assert cli.main(args) == 2
    assert "no GGUF build is published" in capsys.readouterr().err


def test_v2_modelfile_not_written(tmp_path, capsys):
    out = tmp_path / "Modelfile.v2"
    assert cli.main(["modelfile", "v2", "-o", str(out)]) == 2
    assert not out.exists()
    assert "no GGUF build is published" in capsys.readouterr().err


@pytest.mark.parametrize("mirror", [False, True])
def test_v2_generate_adapter(monkeypatch, capsys, mirror):
    seen = {}

    def fake_load(v, **kwargs):
        seen["repo"] = v.adapter_mirror if kwargs["mirror"] else v.adapter_repo
        return "model", "tokenizer"

    monkeypatch.setattr(loaders, "load_adapter", fake_load)
    monkeypatch.setattr(loaders, "generate_adapter", lambda *args: "answer")
    args = ["generate", "-v", "v2", "--4bit", "-p", "What should a report include?"]
    if mirror:
        args.append("--mirror")
    assert cli.main(args) == 0
    assert seen["repo"] == ("GLASSEYE" if mirror else "cyberviser") + "/glasseye-bbp-v2"
    assert capsys.readouterr().out.strip() == "answer"
