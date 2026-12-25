import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging

_EVENT_STREAM_CONTENT_TYPE: Final = "text/event-stream"
_EVENT_STREAM_SEPARATOR_RE: Final = re.compile(r"(\r\n\r\n|\n\n|\r\r)")
_LINE_BREAK_RE: Final = re.compile(r"(\r\n|\n|\r)")
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class _ParsedBlock:
    raw: str
    separator: str
    content_index: int | None
    text: str | None
    data_line_indices: tuple[int, ...]
    payload: Mapping[str, object] | None
    line_parts: tuple[str, ...]


def _split_sse_blocks(text: str) -> tuple[tuple[str, str], ...]:
    parts: Final = _EVENT_STREAM_SEPARATOR_RE.split(text)
    pairs: Final = tuple((parts[i], parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2))
    return tuple(pair for pair in pairs if pair[0] or pair[1])


def _parse_block(raw: str, separator: str) -> _ParsedBlock:
    line_parts: Final = tuple(_LINE_BREAK_RE.split(raw))
    data_line_indices: Final = tuple(idx for idx in range(0, len(line_parts), 2) if line_parts[idx].startswith("data:"))
    if not data_line_indices:
        return _ParsedBlock(raw, separator, None, None, (), None, line_parts)

    data_text: Final = "\n".join(line_parts[idx][5:].lstrip(" ") for idx in data_line_indices)
    try:
        payload: Final = _JSON_OBJECT.validate_python(json.loads(data_text))
    except (json.JSONDecodeError, ValidationError):
        return _ParsedBlock(raw, separator, None, None, (), None, line_parts)

    if payload.get("type") != "content_block_delta":
        return _ParsedBlock(raw, separator, None, None, (), None, line_parts)

    raw_delta: Final = payload.get("delta")
    try:
        delta: Final = _JSON_OBJECT.validate_python(raw_delta)
    except ValidationError:
        return _ParsedBlock(raw, separator, None, None, (), None, line_parts)

    delta_text: Final = delta.get("text")
    if delta.get("type") != "text_delta" or not isinstance(delta_text, str):
        return _ParsedBlock(raw, separator, None, None, (), None, line_parts)

    raw_index: Final = payload.get("index")
    content_index: Final = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else 0
    return _ParsedBlock(raw, separator, content_index, delta_text, data_line_indices, payload, line_parts)


def _group_blocks_by_index(blocks: Sequence[_ParsedBlock]) -> tuple[tuple[int, tuple[int, ...]], ...]:
    group_order: Final = tuple(
        dict.fromkeys(block.content_index for block in blocks if block.content_index is not None)
    )
    return tuple(
        (group_key, tuple(i for i, block in enumerate(blocks) if block.content_index == group_key))
        for group_key in group_order
    )


def _redistribute_text(original_lengths: Sequence[int], rewritten: str) -> tuple[str, ...]:
    if not original_lengths:
        return ()
    if len(original_lengths) == 1:
        return (rewritten,)

    chunks: Final = tuple(
        rewritten[sum(original_lengths[:idx]) : sum(original_lengths[: idx + 1])]
        for idx in range(len(original_lengths) - 1)
    )
    prefix_len: Final = sum(original_lengths[:-1])
    return (*chunks, rewritten[prefix_len:])


def _dropped_line_indices(data_line_indices: Sequence[int]) -> frozenset[int]:
    return frozenset(
        idx for data_idx in data_line_indices[1:] for idx in (data_idx - 1, data_idx)
    )  # comprehension-ok: pairs each continuation line with its preceding break


def _build_replacements(
    blocks: Sequence[_ParsedBlock],
    groups: Sequence[tuple[int, tuple[int, ...]]],
    rewritten_texts: Sequence[str],
) -> Mapping[int, str]:
    pairs: Final = tuple(
        pair
        for (_, block_indices), rewritten in zip(groups, rewritten_texts)
        for pair in zip(
            block_indices,
            _redistribute_text(tuple(len(blocks[i].text or "") for i in block_indices), rewritten),
        )
    )  # comprehension-ok: flattens group chunks back to block indices
    return dict(pairs)


def _rebuild_block(block: _ParsedBlock, new_text: str) -> str:
    if block.payload is None or not block.data_line_indices:
        return block.raw + block.separator

    raw_delta: Final = block.payload.get("delta")
    delta_mapping: Final = raw_delta if isinstance(raw_delta, Mapping) else {}
    updated_payload: Final = {
        **block.payload,
        "delta": {**delta_mapping, "text": new_text},
    }
    encoded_data: Final = f"data: {json.dumps(updated_payload)}"
    first_data_idx: Final = block.data_line_indices[0]
    dropped_indices: Final = _dropped_line_indices(block.data_line_indices)
    rebuilt_parts: Final = tuple(
        encoded_data if idx == first_data_idx else part
        for idx, part in enumerate(block.line_parts)
        if idx not in dropped_indices
    )
    return "".join(rebuilt_parts) + block.separator


def _extract_rewritten_texts(processed: object, expected_count: int) -> tuple[str, ...] | None:
    if not isinstance(processed, dict):
        return None
    content: Final = processed.get("content")
    if not isinstance(content, list) or len(content) < expected_count:
        return None
    texts: Final = tuple(
        block["text"]
        for block in content[:expected_count]
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    )
    if len(texts) != expected_count:
        return None
    return texts


class AnthropicPassthroughGuardrailHandler(BaseTranslation):
    @staticmethod
    def is_event_stream_content_type(content_type: str) -> bool:
        return _EVENT_STREAM_CONTENT_TYPE in content_type.lower()

    @staticmethod
    def event_stream_media_type() -> str:
        return _EVENT_STREAM_CONTENT_TYPE

    @staticmethod
    def event_stream_endpoint_is_de_anonymizable(endpoint: str, model: str, body: object) -> bool:
        _ = (model, body)
        return endpoint.rstrip("/").endswith("/messages")

    @staticmethod
    async def de_anonymize_event_stream(
        body_bytes: bytes,
        proxy_logging_obj: "ProxyLogging",
        user_api_key_dict: "UserAPIKeyAuth",
        data: dict[str, object],  # mutable-ok: the request dict post_call hooks receive
    ) -> bytes:
        try:
            decoded: Final = body_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return body_bytes

        blocks: Final = tuple(_parse_block(raw, sep) for raw, sep in _split_sse_blocks(decoded))
        groups: Final = _group_blocks_by_index(blocks)
        if not groups:
            return body_bytes

        group_texts: Final = tuple(
            "".join(blocks[idx].text or "" for idx in block_indices) for _, block_indices in groups
        )
        synthetic_response: Final[dict[str, object]] = {  # mutable-ok: post_call hooks expect dict
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": text} for text in group_texts],
            "stop_reason": "end_turn",
        }

        processed: Final = await proxy_logging_obj.post_call_success_hook(
            data=data,
            user_api_key_dict=user_api_key_dict,
            response=synthetic_response,
        )
        rewritten_texts: Final = _extract_rewritten_texts(processed, len(groups))
        if rewritten_texts is None:
            verbose_proxy_logger.debug(
                "AnthropicPassthroughGuardrailHandler: post_call_success_hook returned %s, leaving stream unmodified",
                type(processed).__name__,
            )
            return body_bytes

        replacements: Final = _build_replacements(blocks, groups, rewritten_texts)
        rebuilt: Final = "".join(
            _rebuild_block(block, replacements[idx]) if idx in replacements else block.raw + block.separator
            for idx, block in enumerate(blocks)
        )
        return rebuilt.encode("utf-8")

    async def process_input_messages(
        self,
        data: dict,  # mutable-ok: matches BaseTranslation signature
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> object:
        _ = (guardrail_to_apply, litellm_logging_obj)
        return data

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: Mapping[str, object] | None = None,
    ) -> object:
        _ = (guardrail_to_apply, litellm_logging_obj, user_api_key_dict, request_data)
        return response
