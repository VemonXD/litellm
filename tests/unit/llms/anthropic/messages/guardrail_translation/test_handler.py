import json
from collections.abc import Mapping
from functools import reduce
from typing import Final, cast

import pytest

from litellm.llms.pass_through.guardrail_translation.handler import LlmPassthroughRouteHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging


def _apply_replacements(text: str, replacements: Mapping[str, str]) -> str:
    return reduce(lambda acc, pair: acc.replace(pair[0], pair[1]), replacements.items(), text)


class _FakeRestoreProxyLogging:
    def __init__(self, replacements: Mapping[str, str]) -> None:
        self.replacements: Final = replacements
        self.captured_texts: tuple[str, ...] = ()

    async def post_call_success_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
    ) -> object:
        _ = (data, user_api_key_dict)
        if not isinstance(response, dict):
            return response
        content: Final = response.get("content")
        if not isinstance(content, list):
            return response
        captured: Final = tuple(
            block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
        self.captured_texts = (*self.captured_texts, *captured)
        updated_content: Final = [
            {**block, "text": _apply_replacements(block["text"], self.replacements)}
            if isinstance(block, dict) and isinstance(block.get("text"), str)
            else block
            for block in content
        ]
        return {**response, "content": updated_content}


def _sse_event(event_type: str, payload: Mapping[str, object], sep: str = "\n\n") -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(payload)}{sep}".encode()


def _parse_block_delta(block: str) -> tuple[int, str] | None:
    if not block.strip():
        return None
    data_lines: Final = tuple(line[5:].lstrip(" ") for line in block.split("\n") if line.startswith("data:"))
    if not data_lines:
        return None
    payload: Final = json.loads("\n".join(data_lines))
    if payload.get("type") != "content_block_delta":
        return None
    delta: Final = payload.get("delta")
    if isinstance(delta, dict) and delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
        return (int(payload.get("index", 0)), delta["text"])
    return None


def _parse_text_deltas(stream_bytes: bytes) -> tuple[tuple[int, str], ...]:
    normalized: Final = stream_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    parsed: Final = tuple(_parse_block_delta(block) for block in normalized.split("\n\n"))
    return tuple(item for item in parsed if item is not None)


def test_anthropic_passthrough_handler_is_registered_for_sse() -> None:
    assert LlmPassthroughRouteHandler.is_event_stream_response("anthropic", "text/event-stream; charset=utf-8") is True
    assert LlmPassthroughRouteHandler.event_stream_media_type("anthropic") == "text/event-stream"
    assert (
        LlmPassthroughRouteHandler.supports_event_stream_de_anonymization(
            "anthropic", "/v1/messages", "claude-haiku-4-5", {}
        )
        is True
    )
    assert (
        LlmPassthroughRouteHandler.supports_event_stream_de_anonymization(
            "anthropic", "/v1/complete", "claude-haiku-4-5", {}
        )
        is False
    )


@pytest.mark.asyncio
async def test_anthropic_sse_restores_placeholder_split_across_deltas() -> None:
    stream_bytes: Final = b"".join(
        [
            _sse_event("message_start", {"type": "message_start", "message": {"id": "msg_1"}}),
            _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "My"}},
            ),
            _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": " colleague <PERSON"},
                },
            ),
            _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "_1> ships"},
                },
            ),
            _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " software."}},
            ),
            _sse_event("message_stop", {"type": "message_stop"}),
        ]
    )
    proxy_logging: Final = _FakeRestoreProxyLogging({"<PERSON_1>": "John Smith"})

    output: Final = await LlmPassthroughRouteHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=cast(ProxyLogging, proxy_logging),  # cast-ok: test double for ProxyLogging
        user_api_key_dict=UserAPIKeyAuth(),
        data={"custom_llm_provider": "anthropic", "endpoint": "/v1/messages"},
    )

    assert proxy_logging.captured_texts == ("My colleague <PERSON_1> ships software.",)
    deltas: Final = _parse_text_deltas(output)
    assert "".join(chunk for _, chunk in deltas) == "My colleague John Smith ships software."
    assert b"event: message_start\n" in output
    assert b"event: message_stop\n" in output


@pytest.mark.asyncio
async def test_anthropic_sse_handles_multiple_blocks_and_crlf_framing() -> None:
    stream_bytes: Final = b"".join(
        [
            _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi <PER"}},
                sep="\n\n",
            ),
            _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Call <PHO"}},
                sep="\n\n",
            ),
            _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "SON_1>."}},
                sep="\n\n",
            ),
            _sse_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "NE_1>."}},
                sep="\n\n",
            ),
        ]
    ).replace(b"\n", b"\r\n")
    proxy_logging: Final = _FakeRestoreProxyLogging({"<PERSON_1>": "Alice", "<PHONE_1>": "555-0100"})

    output: Final = await LlmPassthroughRouteHandler.de_anonymize_event_stream(
        body_bytes=stream_bytes,
        proxy_logging_obj=cast(ProxyLogging, proxy_logging),  # cast-ok: test double for ProxyLogging
        user_api_key_dict=UserAPIKeyAuth(),
        data={"custom_llm_provider": "anthropic", "endpoint": "/v1/messages"},
    )

    assert proxy_logging.captured_texts == ("Hi <PERSON_1>.", "Call <PHONE_1>.")
    deltas: Final = _parse_text_deltas(output)
    assert "".join(chunk for idx, chunk in deltas if idx == 0) == "Hi Alice."
    assert "".join(chunk for idx, chunk in deltas if idx == 1) == "Call 555-0100."
    assert b"\r\n\r\n" in output
