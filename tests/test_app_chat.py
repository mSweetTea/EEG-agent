import pytest
import json
from unittest.mock import patch, MagicMock
from pathlib import Path

from eeg_service.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"EEG" in resp.data


def test_chat_missing_body(client):
    resp = client.post("/api/chat", data="", content_type="application/json")
    assert resp.status_code == 400


def test_chat_missing_messages_key(client):
    resp = client.post("/api/chat", json={"session_id": "x"})
    assert resp.status_code == 400


def test_chat_empty_messages(client):
    resp = client.post("/api/chat", json={"messages": []})
    assert resp.status_code == 400


def test_chat_streams_sse_content_type(client):
    """POST /api/chat 应返回 text/event-stream"""
    def fake_stream(*args, **kwargs):
        yield 'data: {"type": "token", "content": "你好"}\n\n'
        yield 'data: {"type": "done"}\n\n'

    with patch("eeg_service.app.chat_stream", side_effect=fake_stream):
        resp = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "测试"}]},
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.content_type


def test_chat_invalid_messages_format(client):
    resp = client.post("/api/chat", json={"messages": [42, "hello"]})
    assert resp.status_code == 400


def test_chat_streams_done_event(client):
    """响应体应包含 done 事件"""
    def fake_stream(*args, **kwargs):
        yield 'data: {"type": "done"}\n\n'

    with patch("eeg_service.app.chat_stream", side_effect=fake_stream):
        resp = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "测试"}]},
        )
    body = resp.get_data(as_text=True)
    assert '"done"' in body
