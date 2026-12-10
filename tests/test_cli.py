"""Tests for the command line."""

from pathlib import Path

import pytest

from src.cli import load_folder, main, snippet
from src.search_engine import SearchResult


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "animaux").mkdir()
    (tmp_path / "animaux" / "chat.md").write_text("# Le chat\n\nIl dort.", encoding="utf-8")
    (tmp_path / "train.txt").write_text("Le train roule vite", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("le la les", encoding="utf-8")
    (tmp_path / "code.py").write_text("chat = 1", encoding="utf-8")
    return tmp_path


def test_load_folder_reads_subfolders_and_skips_other_files(folder):
    paths, texts = load_folder(folder)
    assert [path.name for path in paths] == ["chat.md", "train.txt"]
    assert texts[1] == "Le train roule vite"


def test_query(folder, capsys):
    assert main([str(folder), "--query", "chats", "--stem"]) == 0
    output = capsys.readouterr().out
    assert "2 files" in output
    assert "chat.md" in output
    assert "train.txt" not in output


def test_query_without_result(folder, capsys):
    main([str(folder), "-q", "licorne"])
    assert "No result" in capsys.readouterr().out


def test_interactive_loop(folder, capsys, monkeypatch):
    answers = iter(["train", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert main([str(folder), "--scoring", "tfidf"]) == 0
    assert "train.txt" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["-k", "0"], ["--scoring", "magic"]])
def test_invalid_options(folder, extra):
    with pytest.raises(SystemExit):
        main([str(folder), "-q", "chat", *extra])


def test_missing_folder(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nope"), "-q", "chat"])


def test_folder_without_text(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path), "-q", "chat"])


def test_snippet():
    assert snippet("\n\n  # Title  \nbody") == "# Title"
    assert len(snippet("a" * 200)) == 70


def test_mode_is_sent_to_hybrid_search(folder, capsys, monkeypatch):
    class FakeHybrid:
        def search(self, query, k, mode):
            assert (query, k, mode) == ("toutou", 3, "vector")
            return [SearchResult("Le chat", 0.5, 0)]

    monkeypatch.setattr("src.cli.open_hybrid", lambda engine, texts: FakeHybrid())
    assert main([str(folder), "-q", "toutou", "--mode", "vector"]) == 0
    assert "chat.md" in capsys.readouterr().out