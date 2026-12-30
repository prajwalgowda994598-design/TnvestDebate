"""Tests for app/project_chatbot.py (offline — the LLM client is mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.project_chatbot import ProjectChatbot, Document, get_chatbot


def _docs() -> list[Document]:
    return [
        Document("a#0", "app/debate_replay.py", "build replay of the debate transcript", "code"),
        Document("b#0", "app/tools/news.py", "fetch rss headlines for a ticker", "code"),
        Document("c#0", "README.md", "run the tests with pytest", "doc"),
    ]


@pytest.fixture
def bot() -> ProjectChatbot:
    b = ProjectChatbot()
    b.set_documents(_docs())
    return b


def test_chunk_overlaps_and_covers_all_lines():
    text = "\n".join(f"line{i}" for i in range(100))
    chunks = ProjectChatbot._chunk(text)
    assert len(chunks) > 1
    assert chunks[0].startswith("line0")
    assert "line99" in chunks[-1]


def test_chunk_empty_text():
    assert ProjectChatbot._chunk("") == []


def test_retrieval_ranks_relevant_doc_first(bot):
    assert bot.retrieve_relevant_docs("how does the debate replay work", top_k=1)[0].id == "a#0"


def test_retrieval_matches_file_name_tokens(bot):
    assert bot.retrieve_relevant_docs("news", top_k=1)[0].path == "app/tools/news.py"


def test_retrieval_no_overlap_returns_empty(bot):
    assert bot.retrieve_relevant_docs("zebra quantum", top_k=3) == []


def test_implementation_outranks_tests_and_readme():
    b = ProjectChatbot()
    b.set_documents([
        Document("t#0", "tests/test_fact_check.py", "fact check gate gate gate", "code"),
        Document("r#0", "README.md", "fact check gate gate", "doc"),
        Document("i#0", "app/verify/fact_check.py", "fact check gate", "code"),
    ])
    assert b.retrieve_relevant_docs("fact check gate", top_k=3)[0].path == "app/verify/fact_check.py"


def test_retrieval_limits_chunks_per_file():
    b = ProjectChatbot()
    b.set_documents(
        [Document(f"a#{i}", "app/a.py", "debate", "code") for i in range(5)]
        + [Document("b#0", "app/b.py", "debate", "code")]
    )
    paths = [d.path for d in b.retrieve_relevant_docs("debate", top_k=5)]
    assert paths.count("app/a.py") == 2 and "app/b.py" in paths


def test_retrieval_empty_index():
    assert ProjectChatbot().retrieve_relevant_docs("debate") == []


def test_index_project_skips_venv_and_reads_files(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "x.py").write_text("def debate(): pass\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "skip.py").write_text("secret", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    b = ProjectChatbot()
    assert b.index_project(tmp_path) == 1
    assert b.documents[0].path == "app/x.py"


def test_answer_without_llm_client(bot):
    with patch("app.project_chatbot.llm.fast_client", None):
        r = bot.answer("debate?")
    assert r["confidence"] == 0.0 and r["sources"] == []


def test_answer_no_relevant_docs(bot):
    with patch("app.project_chatbot.llm.fast_client", MagicMock()):
        r = bot.answer("zebra quantum")
    assert r["confidence"] == 0.0 and "couldn't find" in r["answer"]


def test_answer_success_records_per_user_history(bot):
    with patch("app.project_chatbot.llm.fast_client", MagicMock()), \
         patch("app.project_chatbot.llm._call_once", return_value="It builds a replay.") as call:
        r = bot.answer("debate replay", user_id=1)
    assert r["answer"] == "It builds a replay."
    assert "app/debate_replay.py" in r["sources"]
    assert r["confidence"] > 0
    system_msg = call.call_args.args[2][0]["content"]
    assert "app/debate_replay.py" in system_msg
    assert [m.role for m in bot.get_history(1)] == ["user", "assistant"]
    assert bot.get_history(2) == []


def test_history_is_sent_on_followup_and_capped(bot):
    with patch("app.project_chatbot.llm.fast_client", MagicMock()), \
         patch("app.project_chatbot.llm._call_once", return_value="ok") as call:
        for _ in range(8):
            bot.answer("debate replay", user_id=1)
    assert len(bot.get_history(1)) == 6
    # last call: system + 6 prior history msgs (capped) + new question
    assert len(call.call_args.args[2]) == 8


def test_answer_llm_failure_is_handled_and_not_recorded(bot):
    with patch("app.project_chatbot.llm.fast_client", MagicMock()), \
         patch("app.project_chatbot.llm._call_once", side_effect=RuntimeError("boom")):
        r = bot.answer("debate replay", user_id=1)
    assert r["confidence"] == 0.0
    assert bot.get_history(1) == []


def test_clear_history(bot):
    with patch("app.project_chatbot.llm.fast_client", MagicMock()), \
         patch("app.project_chatbot.llm._call_once", return_value="ok"):
        bot.answer("debate replay", user_id=1)
    bot.clear_history(1)
    assert bot.get_history(1) == []


def test_get_chatbot_is_singleton():
    assert get_chatbot() is get_chatbot()


# ── API ────────────────────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path):
    with patch("app.auth.DB_PATH", tmp_path / "chat_users.db"):
        from app.auth import init_db
        init_db()
        from fastapi.testclient import TestClient
        from app.api import app
        with TestClient(app) as c:
            yield c


def _auth(client) -> dict:
    client.post("/auth/register", json={"email": "c@x.com", "name": "C", "password": "pass12345"})
    tok = client.post("/auth/login", json={"email": "c@x.com", "password": "pass12345"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_api_chat_requires_auth(client):
    assert client.post("/api/chat", json={"question": "hi"}).status_code == 401
    assert client.get("/api/chat/history").status_code == 401


def test_api_chat_empty_question(client):
    r = client.post("/api/chat", json={"question": "  "}, headers=_auth(client))
    assert r.status_code == 400


def test_api_chat_answer_history_and_clear(client):
    h = _auth(client)
    fake = {"answer": "A", "sources": ["app/x.py"], "confidence": 0.7}
    with patch("app.api.get_chatbot") as gc:
        bot = ProjectChatbot()
        gc.return_value = bot
        with patch.object(bot, "answer", return_value=fake):
            r = client.post("/api/chat", json={"question": "q"}, headers=h)
        assert r.status_code == 200
        assert r.json()["answer"] == "A" and r.json()["conversation_id"].startswith("conv_")
        assert client.get("/api/chat/history", headers=h).json() == {"messages": []}
        c = client.post("/api/chat", json={"clear_history": True}, headers=h)
        assert c.json() == {"cleared": True}
