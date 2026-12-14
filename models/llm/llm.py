import json
import re
from collections.abc import Generator
from copy import deepcopy
from html import escape, unescape

from dify_plugin import OAICompatLargeLanguageModel
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessageFunction,
    UserPromptMessage,
)
from dify_plugin.errors.model import CredentialsValidateFailedError, InvokeError


class _SparkStream:
    """Keep each tool delta's original call ID before the SDK merges by ID."""

    def __init__(self, response):
        self.response = response

    def iter_lines(self, **kwargs):
        call_ids = {}
        for line in self.response.iter_lines(**kwargs):
            try:
                payload = json.loads(line.strip().removeprefix("data:").lstrip())
            except (ValueError, TypeError):
                yield line
                continue
            if not isinstance(payload, dict):
                yield line
                continue
            if payload.get("error"):
                raise InvokeError(str(payload["error"]))
            changed = False
            for choice in payload.get("choices") or []:
                for call in (choice.get("delta") or {}).get("tool_calls") or []:
                    index = call.get("index")
                    if index is None:
                        continue
                    if call.get("id"):
                        call_ids[index] = call["id"]
                    elif index in call_ids:
                        call["id"] = call_ids[index]
                        changed = True
            yield "data: " + json.dumps(payload, ensure_ascii=False) if changed else line


class SparkMaaSLargeLanguageModel(OAICompatLargeLanguageModel):
    ENDPOINT = "https://maas-api.cn-huabei-1.xf-yun.com/v2"
    _THINK_MARKER = "<!--dify-sparkmaas-reasoning-->"
    _THINK_PATTERN = re.compile(
        r"^<think>\n<!--dify-sparkmaas-reasoning-->(.*?)\n</think>", re.DOTALL
    )

    def _credentials(self, credentials: dict) -> dict:
        # Use only the declared credential. Neither endpoint overrides nor extra
        # authentication headers are exposed by this fixed-provider plugin.
        key = (credentials.get("api_key") or "").strip()
        if key.lower() == "bearer":
            key = ""
        elif key.lower().startswith("bearer "):
            key = key[7:].strip()
        if not key:
            raise CredentialsValidateFailedError("A Spark MaaS API key is required.")
        return {
            "api_key": key,
            "endpoint_url": self.ENDPOINT,
            "mode": "chat",
            "function_calling_type": "tool_call",
        }

    @staticmethod
    def _safe_error(error: Exception, key: str) -> InvokeError:
        return InvokeError(str(error).replace(key, "[REDACTED]"))

    def _invoke(
        self, model, credentials, prompt_messages, model_parameters,
        tools=None, stop=None, stream=True, user=None,
    ):
        credentials = self._credentials(credentials)
        parameters = deepcopy(model_parameters)
        for name in ("temperature", "top_p", "presence_penalty", "frequency_penalty"):
            parameters.pop(name, None)
        thinking = parameters.get("thinking")
        if isinstance(thinking, str):
            parameters["thinking"] = {"type": thinking}
        elif thinking is None:
            parameters.pop("thinking", None)
        # Preserve an explicit budget, including small auxiliary-call budgets.
        legacy_budget = parameters.pop("max_tokens", None)
        if "max_completion_tokens" not in parameters and legacy_budget is not None:
            parameters["max_completion_tokens"] = legacy_budget
        if stream:
            parameters["stream_options"] = {"include_usage": True}
        if tools:
            parameters["tools"] = list(parameters.get("tools") or []) + [
                PromptMessageFunction(function=tool).model_dump() for tool in tools
            ]
            parameters.setdefault("tool_choice", "auto")
        try:
            result = super()._invoke(
                model, credentials, prompt_messages, parameters,
                None, stop, stream, user,
            )
        except Exception as error:
            raise self._safe_error(error, credentials["api_key"]) from None
        if isinstance(result, Generator):
            return self._safe_stream(result, credentials["api_key"])
        return result

    def _safe_stream(self, result, key):
        try:
            yield from result
        except Exception as error:
            raise self._safe_error(error, key) from None
        finally:
            result.close()

    def validate_credentials(self, model: str, credentials: dict) -> None:
        try:
            with self.timing_context():
                result = self._invoke(
                    model, credentials, [UserPromptMessage(content="Reply OK.")],
                    {"thinking": "disabled", "max_tokens": 32}, stream=False,
                )
            if not result.message.content:
                raise CredentialsValidateFailedError("The credential probe returned no text.")
        except CredentialsValidateFailedError:
            raise
        except Exception as error:
            raise CredentialsValidateFailedError(str(error)) from None

    def invoke(self, *args, **kwargs):
        # The SDK's non-streaming LLMResult discards finish_reason when turned
        # into a Dify chunk. Carry it through the plugin's response metadata.
        for chunk in super().invoke(*args, **kwargs):
            metadata = chunk.delta.message.opaque_body or {}
            if chunk.delta.finish_reason is None and metadata.get("finish_reason"):
                chunk.delta.finish_reason = metadata["finish_reason"]
            yield chunk

    def _validate_and_filter_model_parameters(self, model, model_parameters, credentials):
        # An optional null has the same meaning as an absent parameter. Avoid
        # the SDK's template fallback reintroducing a null max_tokens value.
        return super()._validate_and_filter_model_parameters(
            model, {k: v for k, v in model_parameters.items() if v is not None}, credentials
        )

    def _handle_generate_response(self, model, credentials, response, prompt_messages):
        try:
            payload = response.json()
            result = super()._handle_generate_response(
                model, credentials, response, prompt_messages
            )
            output = payload["choices"][0]
            reasoning = output.get("message", {}).get("reasoning_content")
            metadata = {"finish_reason": output.get("finish_reason")}
            if isinstance(reasoning, str):
                metadata["reasoning_content"] = reasoning
                if reasoning:
                    result.message.content = (
                        f"<think>\n{self._THINK_MARKER}"
                        f"{escape(reasoning, quote=False)}\n</think>"
                        f"{result.message.content or ''}"
                    )
            result.message.opaque_body = metadata
            return result
        finally:
            response.close()

    def _handle_generate_stream_response(self, model, credentials, response, prompt_messages):
        try:
            yield from super()._handle_generate_stream_response(
                model, credentials, _SparkStream(response), prompt_messages
            )
        finally:
            response.close()

    def _create_final_llm_result_chunk(self, **kwargs):
        reason = kwargs.get("finish_reason")
        if not reason or reason == "Non-JSON encountered.":
            raise InvokeError("Spark MaaS returned an incomplete or malformed stream.")
        return super()._create_final_llm_result_chunk(**kwargs)

    def _wrap_thinking_by_reasoning_content(self, delta, is_reasoning):
        content = delta.get("content") or ""
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if not reasoning:
            return ("\n</think>" if is_reasoning else "") + content, False
        output = escape(reasoning, quote=False)
        if not is_reasoning:
            output = f"<think>\n{self._THINK_MARKER}" + output
        if content or delta.get("tool_calls") or delta.get("function_call"):
            return output + "\n</think>" + content, False
        return output, True

    def _convert_prompt_message_to_dict(self, message, credentials=None):
        converted = super()._convert_prompt_message_to_dict(message, credentials)
        if isinstance(message, AssistantPromptMessage):
            content = message.content
            metadata = message.opaque_body or {}
            reasoning = metadata.get("reasoning_content")
            if isinstance(content, str):
                match = self._THINK_PATTERN.match(content)
                if match:
                    converted["content"] = content[match.end():]
                    if reasoning is None:
                        reasoning = unescape(match.group(1))
            if isinstance(reasoning, str):
                converted["reasoning_content"] = reasoning
        return converted
