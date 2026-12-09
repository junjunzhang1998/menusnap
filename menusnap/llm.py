"""LLM access through LiteLLM (Vertex AI Gemini), with token and latency tracking.

Every call goes through one LLM object so the pipeline can report tokens and latency per stage.
Tests and the offline eval use FakeLLM, which answers from Python functions and makes no
network calls.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

MODEL = os.environ.get("MENUSNAP_MODEL", "vertex_ai/gemini-3.5-flash-lite")
VERTEX_LOCATION = os.environ.get("MENUSNAP_VERTEX_LOCATION", "global")
EMBEDDING_MODEL = os.environ.get("MENUSNAP_EMBEDDING_MODEL", "vertex_ai/text-multilingual-embedding-002")
EMBEDDING_LOCATION = os.environ.get("MENUSNAP_EMBEDDING_LOCATION", "us-central1")
LLM_TIMEOUT_SECONDS = float(os.environ.get("MENUSNAP_LLM_TIMEOUT", "40"))
EMBED_TIMEOUT_SECONDS = 15.0


class LLMError(Exception):
    pass


TRANSIENT_STATUS = {429, 500, 502, 503, 504}
TRANSIENT_NAMES = {"RateLimitError", "InternalServerError", "ServiceUnavailableError", "APIConnectionError"}


def is_transient(error: BaseException) -> bool:
    """A provider error worth one retry: a 5xx or a rate limit (429). Looks through LLMError to its cause."""
    e = error.__cause__ if isinstance(error, LLMError) and error.__cause__ is not None else error
    return getattr(e, "status_code", None) in TRANSIENT_STATUS or type(e).__name__ in TRANSIENT_NAMES


@dataclass
class CallRecord:
    stage: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int


@dataclass
class Trace:
    """What every LLM and embedding call cost, plus wall time per pipeline stage."""

    calls: list[CallRecord] = field(default_factory=list)
    stage_seconds: dict[str, float] = field(default_factory=dict)

    def add_stage_time(self, stage: str, seconds: float) -> None:
        self.stage_seconds[stage] = round(self.stage_seconds.get(stage, 0.0) + seconds, 3)

    def summary(self) -> dict:
        prompt = sum(c.prompt_tokens for c in self.calls)
        completion = sum(c.completion_tokens for c in self.calls)
        by_stage: dict[str, dict] = {}
        for c in self.calls:
            s = by_stage.setdefault(c.stage, {"calls": 0, "tokens": 0, "seconds": 0.0})
            s["calls"] += 1
            s["tokens"] += c.prompt_tokens + c.completion_tokens
            s["seconds"] = round(s["seconds"] + c.seconds, 3)
        return {
            "llm_calls": len(self.calls),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "by_stage": by_stage,
            "stage_seconds": dict(self.stage_seconds),
        }


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall]
    raw_message: Any = None  # the provider message, to send back in a tool conversation
    grounding: list = field(default_factory=list)  # Vertex grounding metadata (Google Search), if any


class LLM:
    """Real model calls through LiteLLM."""

    def __init__(self, model: str = MODEL, location: str = VERTEX_LOCATION):
        # No temperature: gemini-3.5-flash-lite on Vertex rejects it through LiteLLM.
        self.model = model
        self.location = location

    def chat(self, trace: Trace, stage: str, messages: list[dict], response_format: type[BaseModel] | None = None,
             tools: list[dict] | None = None, tool_choice: str | None = None, timeout: float | None = None) -> Reply:
        import litellm

        litellm.drop_params = True  # drop any parameter a model does not support instead of failing
        # Vertex latency varies a lot; a stuck call becomes an LLMError the pipeline can handle.
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "timeout": timeout or LLM_TIMEOUT_SECONDS}
        if self.model.startswith("vertex_ai/"):
            kwargs["vertex_location"] = self.location
        if response_format is not None:
            kwargs["response_format"] = response_format
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice
        start = time.perf_counter()
        try:
            response = litellm.completion(**kwargs)
        except Exception as e:  # provider errors vary; the pipeline reports them
            raise LLMError(f"{stage}: model call failed ({type(e).__name__}: {str(e)[:200]})") from e
        seconds = time.perf_counter() - start
        usage = getattr(response, "usage", None)
        trace.calls.append(CallRecord(stage, round(seconds, 3), getattr(usage, "prompt_tokens", 0) or 0,
                                      getattr(usage, "completion_tokens", 0) or 0))
        message = response.choices[0].message
        calls = []
        for tc in message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        return Reply(message.content, calls, message, list(getattr(response, "vertex_ai_grounding_metadata", None) or []))

    def message_for_history(self, reply: Reply) -> dict:
        """The assistant message to append before sending tool results back."""
        return reply.raw_message.model_dump() if hasattr(reply.raw_message, "model_dump") else dict(reply.raw_message)


class FakeLLM:
    """Answers every call from `handler(stage, messages, response_format, tools)`.

    The handler returns a pydantic object or dict (turned into JSON content), a str (content),
    or a list of ToolCall. Used by tests and the offline eval: no network, zero tokens.
    """

    def __init__(self, handler: Callable[..., Any]):
        self.handler = handler
        self.log: list[tuple[str, list[dict]]] = []

    def chat(self, trace: Trace, stage: str, messages: list[dict], response_format=None, tools=None, tool_choice=None,
             timeout=None) -> Reply:
        self.log.append((stage, messages))
        out = self.handler(stage, messages, response_format, tools)
        trace.calls.append(CallRecord(stage, 0.0, 0, 0))
        if isinstance(out, list) and out and isinstance(out[0], ToolCall):
            return Reply(None, out, {"role": "assistant", "content": None, "tool_calls": [
                {"id": t.id, "type": "function", "function": {"name": t.name, "arguments": json.dumps(t.arguments)}} for t in out]})
        if isinstance(out, BaseModel):
            out = out.model_dump_json()
        elif isinstance(out, dict):
            out = json.dumps(out)
        return Reply(out, [], {"role": "assistant", "content": out})

    def message_for_history(self, reply: Reply) -> dict:
        return reply.raw_message


def structured(llm, trace: Trace, stage: str, messages: list[dict], schema: type[BaseModel], retries: int = 1,
               timeout: float | None = None) -> BaseModel:
    """Call the model with a Pydantic response_format and validate the answer.

    On invalid JSON the error is sent back once so the model can correct itself.
    """
    attempt_messages = list(messages)
    last_error = ""
    for _ in range(retries + 1):
        reply = llm.chat(trace, stage, attempt_messages, response_format=schema, **({"timeout": timeout} if timeout else {}))
        text = (reply.content or "").strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        try:
            return schema.model_validate_json(text)
        except ValidationError as e:
            last_error = str(e)[:500]
            attempt_messages = list(messages) + [
                {"role": "assistant", "content": reply.content or ""},
                {"role": "user", "content": f"That was not valid JSON for the schema: {last_error}. Reply again with only valid JSON."},
            ]
    raise LLMError(f"{stage}: model did not return valid {schema.__name__}: {last_error}")


# --- embeddings -------------------------------------------------------------------------------


class VertexEmbedder:
    """Multilingual text embeddings from Vertex AI, used for the dense retrieval channel."""

    def __init__(self, model: str = EMBEDDING_MODEL, location: str = EMBEDDING_LOCATION):
        self.model = model
        self.location = location

    def embed(self, texts: list[str], trace: Trace | None = None) -> list[list[float]]:
        import litellm

        start = time.perf_counter()
        response = litellm.embedding(model=self.model, input=texts, vertex_location=self.location, timeout=EMBED_TIMEOUT_SECONDS)
        if trace is not None:
            usage = getattr(response, "usage", None)
            trace.calls.append(CallRecord("embed", round(time.perf_counter() - start, 3),
                                          getattr(usage, "prompt_tokens", 0) or 0, 0))
        return [item["embedding"] for item in response.data]


class CachedEmbedder:
    """Looks up precomputed vectors by exact text; unknown text gets no vector (None).

    The offline eval and tests use this with eval/query_vectors.json, so the dense channel is
    real (vectors from the same Vertex model) but needs no network.
    """

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors

    def embed(self, texts: list[str], trace: Trace | None = None) -> list[list[float] | None]:
        return [self.vectors.get(t) for t in texts]
