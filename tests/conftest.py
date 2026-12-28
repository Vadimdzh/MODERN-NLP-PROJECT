"""Весь путь до HTTP реальный. Подменяем только ответы провайдера."""

import json

import httpx
import pytest
from openai import OpenAI

from core import deepseek
from core.catalog import ROOT, load_catalog


@pytest.fixture(scope="session")
def db():
    return load_catalog()


@pytest.fixture(scope="session")
def cases():
    return {c["id"]: c for c in json.loads((ROOT / "examples/acceptance.json").read_bytes())}


@pytest.fixture
def api(monkeypatch, cases):
    replies, requests = [], []

    def respond(request):
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        body = json.loads(request.content)
        assert body["thinking"] == {"type": "disabled"}
        requests.append(body)
        item = replies.pop(0)
        if isinstance(item, int):
            return httpx.Response(item, json={"error": {"message": "provider details"}})
        if isinstance(item, str):
            item = cases[item]["tool"], cases[item]["args"]
        name, args = item
        call = dict(
            id="tool-id", type="function", function=dict(name=name, arguments=json.dumps(args))
        )
        message = dict(role="assistant", content=None, tool_calls=[call])
        choice = dict(index=0, finish_reason="tool_calls", message=message)
        return httpx.Response(
            200,
            json=dict(
                id="demo",
                object="chat.completion",
                created=1,
                model=body["model"],
                choices=[choice],
            ),
        )

    def mock_client(**kwargs):
        kwargs.pop("http_client", None)
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    monkeypatch.setattr(deepseek, "OpenAI", mock_client)
    return replies, requests
