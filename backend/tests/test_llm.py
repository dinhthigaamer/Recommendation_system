import time

import httpx2
import openai
from conftest import FakeClient, parse_result
from pydantic import BaseModel

from bookrec.llm import call, client_or_none, make_client

REQ = httpx2.Request("POST", "https://api.openai.com")
TIMEOUT_ERR = openai.APITimeoutError(request=REQ)
CONN_ERR = openai.APIConnectionError(request=REQ)


class Out(BaseModel):
    x: int


def test_make_client_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("BOOKREC_LLM_TIMEOUT", raising=False)
    c = make_client()
    assert c.timeout == 12.0 and c.max_retries == 0


def test_make_client_env_and_args(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("BOOKREC_LLM_TIMEOUT", "7")
    assert make_client().timeout == 7.0
    assert make_client(timeout=3, max_retries=1).max_retries == 1


def test_no_client_and_ok():
    assert call(None, instructions="i", input="q", schema=Out).status == "no_client"
    c = FakeClient(parse_result(Out(x=1)))
    r = call(c, instructions="i", input="q", schema=Out, timeout=12)
    assert (r.status, r.output.x, r.tokens_in, r.tokens_out, r.calls) == ("ok", 1, 100, 50, 1)
    assert c.calls[0]["text_format"] is Out and c.calls[0]["timeout"] <= 12


def test_schema_error_is_not_retried():
    c = FakeClient(parse_result(None), parse_result(Out(x=1)))
    assert call(c, instructions="i", input="q", schema=Out).status == "schema_error" and len(c.calls) == 1


def test_timeout_is_not_retried_and_connection_error_is_retried_once():
    c = FakeClient(TIMEOUT_ERR, parse_result(Out(x=1)))
    assert call(c, instructions="i", input="q", schema=Out).status == "timeout" and len(c.calls) == 1
    c = FakeClient(CONN_ERR, parse_result(Out(x=1)))
    r = call(c, instructions="i", input="q", schema=Out)
    assert (r.status, r.calls) == ("ok", 2)
    c = FakeClient(CONN_ERR, CONN_ERR)
    assert call(c, instructions="i", input="q", schema=Out).status == "api_error" and len(c.calls) == 2


def test_deadline_clamps_and_skips():
    c = FakeClient(parse_result(Out(x=1)))
    assert call(c, instructions="i", input="q", schema=Out, deadline=time.monotonic() + 5).status == "ok"
    assert c.calls[0]["timeout"] <= 5
    assert call(c, instructions="i", input="q", schema=Out, deadline=time.monotonic() - 1).status == "timeout"
    assert len(c.calls) == 1


def test_client_or_none(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert client_or_none() is None
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("DEMO_REPLAY", "1")
    assert client_or_none() is None
