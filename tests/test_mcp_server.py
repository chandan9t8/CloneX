import asyncio
from unittest.mock import MagicMock, patch

import pytest

import mcp_server


@pytest.fixture
def mock_store():
    with patch("mcp_server.VectorStore") as mock_cls:
        instance = MagicMock()
        instance.search.return_value = [
            {
                "text": "A BST keeps smaller keys on the left.",
                "score": 0.81234,
                "title": "7. Trees",
                "folder": "DSA",
                "heading": "Binary Search Tree",
                "source": "/vault/DSA/7. Trees.md",
                "chunk_index": 3,
            }
        ]
        mock_cls.return_value = instance
        yield mock_cls, instance


def test_tools_are_registered():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert {t.name for t in tools} == {"search_notes", "ask_notes", "sync_vault"}


def test_search_notes_shape(mock_store):
    result = mcp_server.search_notes("what is a bst")
    assert result == [{
        "title": "7. Trees",
        "folder": "DSA",
        "heading": "Binary Search Tree",
        "score": 0.812,
        "text": "A BST keeps smaller keys on the left.",
    }]


def test_search_notes_uses_absolute_db_path(mock_store):
    mock_cls, _ = mock_store
    mcp_server.search_notes("x")
    assert mock_cls.call_args.kwargs["db_path"] == str(mcp_server.ROOT / "brain_db")


@pytest.mark.parametrize("requested, used", [(0, 1), (5, 5), (100, 20)])
def test_search_notes_clamps_top_k(mock_store, requested, used):
    _, instance = mock_store
    mcp_server.search_notes("x", top_k=requested)
    assert instance.search.call_args.kwargs["top_k"] == used


def test_ask_notes_passes_db_path():
    with patch("mcp_server.ask", return_value={"answer": "a", "sources": []}) as mock_ask:
        assert mcp_server.ask_notes("q") == {"answer": "a", "sources": []}
    mock_ask.assert_called_once_with("q", db_path=mcp_server.DB_PATH)


def test_sync_vault_requires_vault_path(monkeypatch):
    monkeypatch.delenv("VAULT_PATH", raising=False)
    with pytest.raises(ValueError, match="VAULT_PATH"):
        mcp_server.sync_vault()


def test_sync_vault_prints_to_stderr_not_stdout(monkeypatch, capsys):
    monkeypatch.setenv("VAULT_PATH", "/vault")

    def fake_run(vault_path, db_path):
        print("Loading vault...")
        return {"notes": 1, "chunks": 2, "upserted": 2}

    with patch("mcp_server.sync.run", side_effect=fake_run) as mock_run:
        result = mcp_server.sync_vault()

    assert result == {"notes": 1, "chunks": 2, "upserted": 2}
    mock_run.assert_called_once_with("/vault", db_path=mcp_server.DB_PATH)
    out, err = capsys.readouterr()
    assert out == ""
    assert "Loading vault..." in err
