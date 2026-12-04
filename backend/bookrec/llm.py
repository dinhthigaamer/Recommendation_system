"""OpenAI client setup shared by the agent workflows."""
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

import openai
import pydantic
from openai import OpenAI

MODEL = os.environ.get("BOOKREC_MODEL", "gpt-5.4-mini")


def make_client(timeout: float | None = None, max_retries: int = 0) -> OpenAI:
    if timeout is None:
        timeout = float(os.environ.get("BOOKREC_LLM_TIMEOUT", "12"))
    return OpenAI(timeout=timeout, max_retries=max_retries)


def usage(resp) -> dict:
    """Token counts from resp.usage; zeros for anything the response leaves out."""
    u = resp.usage
    if u is None:
        return {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    inp, out = u.input_tokens_details, u.output_tokens_details
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cached_tokens": inp.cached_tokens if inp else 0, "reasoning_tokens": out.reasoning_tokens if out else 0}


@dataclass
class AgentOut:
    status: Literal["ok", "schema_error", "timeout", "api_error", "no_client"]
    output: Any = None  # parsed pydantic object when status == "ok"
    tokens_in: int = 0
    tokens_out: int = 0
    ms: int = 0
    calls: int = 0  # real API calls made; 2 after a retry
    error: str | None = None


def client_or_none() -> OpenAI | None:
    """None without OPENAI_API_KEY or when DEMO_REPLAY=1."""
    if not os.environ.get("OPENAI_API_KEY") or os.environ.get("DEMO_REPLAY") == "1":
        return None
    return make_client()


def call(client, *, instructions: str, input: str, schema: type[pydantic.BaseModel], timeout: float = 12.0,
         deadline: float | None = None, effort: str = "low", max_output_tokens: int = 6000) -> AgentOut:
    """One bounded structured LLM call; retries once on network or 5xx errors. Never raises."""
    t0 = time.monotonic()
    out = AgentOut("no_client")
    if client is None:
        return out
    for attempt in range(2):
        limit = timeout if deadline is None else min(timeout, deadline - time.monotonic())
        if limit < 1:
            out.status, out.error = ("timeout", "no time left") if attempt == 0 else ("api_error", out.error)
            break
        out.calls += 1
        try:
            resp = client.responses.parse(model=MODEL, instructions=instructions, input=input, text_format=schema,
                                          reasoning={"effort": effort}, max_output_tokens=max_output_tokens,
                                          timeout=limit)
            u = usage(resp)
            out.tokens_in, out.tokens_out = out.tokens_in + u["input_tokens"], out.tokens_out + u["output_tokens"]
            if resp.output_parsed is None or resp.status != "completed":
                out.status, out.error = "schema_error", f"no parsed output (status {resp.status})"
            else:
                out.status, out.output, out.error = "ok", resp.output_parsed, None
            break
        except pydantic.ValidationError as e:
            out.status, out.error = "schema_error", f"ValidationError: {e}"
            break
        except openai.APITimeoutError as e:  # before APIConnectionError, its parent: the call used its whole budget
            out.status, out.error = "timeout", f"{type(e).__name__}: {e}"
            break
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            out.status, out.error = "api_error", f"{type(e).__name__}: {e}"
        except openai.OpenAIError as e:
            out.status, out.error = "api_error", f"{type(e).__name__}: {e}"
            break
    out.ms = int((time.monotonic() - t0) * 1000)
    return out
