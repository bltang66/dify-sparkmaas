import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
import yaml
from dify_plugin.entities.model import AIModelEntity
from dify_plugin.entities.model.message import (
    AssistantPromptMessage, PromptMessageTool, SystemPromptMessage,
    TextPromptMessageContent, ToolPromptMessage, UserPromptMessage,
)
from dify_plugin.errors.model import CredentialsValidateFailedError, InvokeError

from models.llm.llm import SparkMaaSLargeLanguageModel
from provider.sparkmaas import SparkMaaSProvider

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["spark-x2.6", "spark-x2.6-4b"]
CREDENTIALS = {"api_key": "test-placeholder-credential"}


@pytest.fixture
def llm():
    schemas = [AIModelEntity.model_validate(yaml.safe_load(
        (ROOT / "models/llm" / f"{model}.yaml").read_text(encoding="utf-8")
    )) for model in MODELS]
    return SparkMaaSLargeLanguageModel(model_schemas=schemas)


def response(message=None, reason="stop", status=200):
    obj = requests.Response()
    obj.status_code = status
    obj.encoding = "utf-8"
    obj._content = json.dumps({
        "id": "test-response", "model": MODELS[0],
        "choices": [{"index": 0, "message": message or {"content": "OK"},
                     "finish_reason": reason}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
    }).encode()
    obj.close = Mock()
    return obj


def stream_response(events):
    obj = response()
    lines = ["data: " + (json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x)
             for x in events]
    obj.iter_lines = Mock(return_value=iter(lines))
    return obj


def event(delta=None, reason=None, usage=None):
    item = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": reason}]}
    if usage:
        item["usage"] = usage
    return item


def post_mock(monkeypatch, reply):
    post = Mock(return_value=reply)
    monkeypatch.setattr("requests.post", post)
    return post


def invoke(llm, model=MODELS[0], parameters=None, stream=False, messages=None, **kwargs):
    return list(llm.invoke(model, CREDENTIALS,
        messages or [UserPromptMessage(content="你好\n\"quoted\" 😀")],
        parameters or {}, stream=stream, **kwargs))


def request_body(post):
    return json.loads(post.call_args.kwargs["data"])


def test_catalog(llm):
    assert yaml.safe_load((ROOT / "models/llm/_position.yaml").read_text()) == MODELS
    for schema in llm.model_schemas:
        rules = {r.name: r for r in schema.parameter_rules}
        assert rules["thinking"].options == ["enabled", "disabled", "auto"]
        assert rules["max_tokens"].max is None
        assert "temperature" not in rules
        assert schema.pricing is None
        assert "vision" not in schema.features


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("thinking", [None, "enabled", "disabled", "auto"])
@pytest.mark.parametrize("budget", [None, 1, 32, 8192, 262143, 262144, 262145])
def test_request_parameters(llm, monkeypatch, model, thinking, budget):
    post = post_mock(monkeypatch, response())
    parameters = {"temperature": 0.2, "top_p": 0.5, "unknown_field": "ignored"}
    if thinking is not None:
        parameters["thinking"] = thinking
    if budget is not None:
        parameters["max_tokens"] = budget
    before = copy.deepcopy(parameters)
    result = invoke(llm, model, parameters)
    sent = request_body(post)
    assert post.call_args.args[0] == llm.ENDPOINT + "/chat/completions"
    assert sent["model"] == model
    assert "temperature" not in sent and "top_p" not in sent
    assert "max_tokens" not in sent and "unknown_field" not in sent
    assert sent.get("max_completion_tokens") == budget
    assert sent.get("thinking") == ({"type": thinking} if thinking else None)
    assert parameters == before
    assert result[-1].delta.finish_reason == "stop"
    assert result[-1].delta.usage.total_tokens == 13


@pytest.mark.parametrize("parameters", [
    {"max_tokens": 0}, {"max_tokens": -1}, {"max_tokens": "32"},
    {"max_tokens": 1.5}, {"thinking": "invalid"}, {"thinking": ""},
])
def test_existing_sdk_parameter_validation(llm, monkeypatch, parameters):
    post = post_mock(monkeypatch, response())
    with pytest.raises(ValueError):
        invoke(llm, parameters=parameters)
    post.assert_not_called()


def test_null_optional_parameters(llm, monkeypatch):
    post = post_mock(monkeypatch, response())
    invoke(llm, parameters={"thinking": None, "max_tokens": None})
    assert "thinking" not in request_body(post)
    assert "max_completion_tokens" not in request_body(post)


def test_budget_conflict_and_inputs_unchanged(llm, monkeypatch):
    post = post_mock(monkeypatch, response())
    parameters = {"max_tokens": 8, "max_completion_tokens": 13, "thinking": {"type": "auto"}}
    credentials = {"api_key": " Bearer test-placeholder-credential ", "endpoint_url": "https://unused.invalid"}
    original = copy.deepcopy((parameters, credentials))
    with llm.timing_context():
        llm._invoke(MODELS[0], credentials, [UserPromptMessage(content="OK")], parameters, stream=False)
    assert request_body(post)["max_completion_tokens"] == 13
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-placeholder-credential"
    assert (parameters, credentials) == original


@pytest.mark.parametrize("credential", [{}, {"api_key": None}, {"api_key": ""}, {"api_key": " Bearer   "}])
def test_missing_key(llm, monkeypatch, credential):
    post = post_mock(monkeypatch, response())
    with pytest.raises(CredentialsValidateFailedError):
        llm.validate_credentials(MODELS[0], credential)
    post.assert_not_called()


@pytest.mark.parametrize("model", MODELS)
def test_credential_probe(llm, monkeypatch, model):
    obj = response()
    post = post_mock(monkeypatch, obj)
    llm.validate_credentials(model, CREDENTIALS)
    sent = request_body(post)
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["max_completion_tokens"] == 32
    assert sent["stream"] is False
    obj.close.assert_called_once()


def test_provider_validation_uses_llm(monkeypatch):
    model = Mock()
    monkeypatch.setattr(SparkMaaSProvider, "get_model_instance", lambda *a: model)
    provider = SparkMaaSProvider.__new__(SparkMaaSProvider)
    provider.validate_provider_credentials(CREDENTIALS)
    model.validate_credentials.assert_called_once_with("spark-x2.6-4b", CREDENTIALS)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_errors_are_redacted(llm, monkeypatch, status):
    obj = response(status=status)
    obj._content = json.dumps({"error": "denied " + CREDENTIALS["api_key"]}).encode()
    post_mock(monkeypatch, obj)
    with pytest.raises(InvokeError) as failure:
        invoke(llm)
    assert CREDENTIALS["api_key"] not in str(failure.value)
    assert str(status) in str(failure.value)


def test_timeout_not_success(llm, monkeypatch):
    post = post_mock(monkeypatch, response())
    post.side_effect = requests.Timeout("request timed out")
    with pytest.raises(InvokeError, match="timed out"):
        invoke(llm)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("stream", [False, True])
def test_reasoning_and_history(llm, monkeypatch, model, stream):
    reasoning = '分析\n</think> & "quote"'
    text = '结论\n"正常" 😀'
    if stream:
        obj = stream_response([
            event({"reasoning_content": reasoning[:4]}),
            event({"reasoning_content": reasoning[4:], "content": text}),
            event(reason="stop", usage={"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}),
            "[DONE]",
        ])
    else:
        obj = response({"content": text, "reasoning_content": reasoning})
    post = post_mock(monkeypatch, obj)
    chunks = invoke(llm, model, stream=stream)
    content = "".join(c.delta.message.content or "" for c in chunks)
    message = AssistantPromptMessage(content=content)
    mapped = llm._convert_prompt_message_to_dict(message, llm._credentials(CREDENTIALS))
    assert mapped["content"] == text
    assert mapped["reasoning_content"] == reasoning
    assert chunks[-1].delta.usage.total_tokens == 13
    assert chunks[-1].delta.finish_reason == "stop"
    if stream:
        assert request_body(post)["stream_options"] == {"include_usage": True}
    obj.close.assert_called_once()


def test_literal_think_content_is_preserved(llm):
    text = '<think>not generated by plugin</think>\n留存'
    mapped = llm._convert_prompt_message_to_dict(AssistantPromptMessage(content=text), llm._credentials(CREDENTIALS))
    assert mapped["content"] == text and "reasoning_content" not in mapped


@pytest.mark.parametrize("stream", [False, True])
def test_tool_roundtrip(llm, monkeypatch, stream):
    arguments = '{"city":"北京\\n海淀","count":2}'
    call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": arguments}}
    if stream:
        obj = stream_response([
            event({"tool_calls": [{**call, "index": 0, "function": {"name": "weather", "arguments": arguments[:8]}}]}),
            event({"tool_calls": [{"index": 0, "function": {"arguments": arguments[8:]}}]}),
            event(reason="tool_calls", usage={"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}), "[DONE]",
        ])
    else:
        obj = response({"content": None, "tool_calls": [call]}, reason="tool_calls")
    post = post_mock(monkeypatch, obj)
    tool = PromptMessageTool(name="weather", description="Get weather", parameters={"type": "object", "properties": {"city": {"type": "string"}}})
    chunks = invoke(llm, stream=stream, tools=[tool])
    calls = [call for chunk in chunks for call in chunk.delta.message.tool_calls]
    assert len(calls) == 1 and calls[0].id == "call_1"
    assert calls[0].function.arguments == arguments
    assert chunks[-1].delta.finish_reason == "tool_calls"
    assert request_body(post)["tools"][0]["function"]["parameters"] == tool.parameters
    post.return_value = response()
    messages = [SystemPromptMessage(content="系统\n指令"), UserPromptMessage(content=[TextPromptMessageContent(data="北京天气")]), AssistantPromptMessage(content="", tool_calls=calls), ToolPromptMessage(tool_call_id="call_1", content='晴\n"20°C"')]
    before = copy.deepcopy(messages)
    invoke(llm, messages=messages, tools=[tool])
    sent = request_body(post)["messages"]
    assert sent[2]["tool_calls"][0]["id"] == sent[3]["tool_call_id"] == "call_1"
    assert sent[3]["content"] == '晴\n"20°C"'
    assert sent[1]["content"] == [{"type": "text", "text": "北京天气"}]
    assert messages == before


@pytest.mark.parametrize("tail", [[], ["[DONE]"], ['{"choices":'], [{"error": {"message": "quota denied"}}]])
def test_stream_failures_are_not_success(llm, monkeypatch, tail):
    obj = stream_response([event({"content": "partial"}), *tail])
    post_mock(monkeypatch, obj)
    with pytest.raises(InvokeError):
        invoke(llm, stream=True)
    obj.close.assert_called_once()


def test_length_terminal_preserved(llm, monkeypatch):
    post_mock(monkeypatch, stream_response([event({"content": "short"}, "length", {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9})]))
    chunks = invoke(llm, stream=True)
    assert chunks[-1].delta.finish_reason == "length"
    assert chunks[-1].delta.usage.completion_tokens == 1


def test_plugin_registration(monkeypatch):
    from dify_plugin import DifyPluginEnv
    from dify_plugin.core.plugin_registration import PluginRegistration
    monkeypatch.chdir(ROOT)
    registration = PluginRegistration(DifyPluginEnv())
    assert registration.configuration.name == "sparkmaas"
    assert len(registration.models_configuration) == 1


def test_interleaved_parallel_tool_calls(llm, monkeypatch):
    obj = stream_response([
        event({"tool_calls": [
            {"index": 0, "id": "a", "type": "function", "function": {"name": "weather", "arguments": '{"city":"'}},
            {"index": 1, "id": "b", "type": "function", "function": {"name": "weather", "arguments": '{"city":"'}},
        ]}),
        event({"tool_calls": [{"index": 1, "function": {"arguments": '上海"}'}}]}),
        event({"tool_calls": [{"index": 0, "function": {"arguments": '北京"}'}}]}),
        event(reason="tool_calls", usage={"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}),
        "[DONE]",
    ])
    post_mock(monkeypatch, obj)
    chunks = invoke(llm, stream=True)
    calls = [t for chunk in chunks for t in chunk.delta.message.tool_calls]
    assert {t.id: json.loads(t.function.arguments) for t in calls} == {
        "a": {"city": "北京"}, "b": {"city": "上海"},
    }


def test_stream_consumer_close_releases_response(llm, monkeypatch):
    obj = stream_response([event({"content": "partial"}), event(reason="stop")])
    post_mock(monkeypatch, obj)
    stream = llm._invoke(MODELS[0], CREDENTIALS, [UserPromptMessage(content="Hi")], {}, stream=True)
    next(stream)
    stream.close()
    obj.close.assert_called_once()


def test_stream_usage_only_terminal(llm, monkeypatch):
    obj = stream_response([
        event({"content": "OK"}, "stop"),
        {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
        "[DONE]",
    ])
    post_mock(monkeypatch, obj)
    chunks = invoke(llm, stream=True)
    assert chunks[-1].delta.usage.total_tokens == 6
    assert chunks[-1].delta.finish_reason == "stop"
