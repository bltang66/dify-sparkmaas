# Spark MaaS for Dify

A community model provider for iFLYTEK Spark MaaS, with `spark-x2.6` and
`spark-x2.6-4b`. Supports text conversations, streaming, thinking controls and
function tools through the Chat Completions API.

## Setup

1. Package this source with the Dify plugin CLI: `dify plugin package .`.
2. In Dify, open **Plugins → Install from local package** and select the `.difypkg`.
3. Open **Settings → Model Provider → Spark MaaS** and enter your MaaS API key.
   The key may be entered with or without the `Bearer ` prefix. This is a MaaS
   key, not the APPID/APISecret/APIKey combination used by older Spark APIs.
4. Select **Spark X2.6** or **Spark X2.6-4B** in a chat app, LLM node or Agent.

The API host is fixed to `https://maas-api.cn-huabei-1.xf-yun.com/v2`.
The Dify plugin runtime needs outbound HTTPS access to this host.
This plugin does not use the separate Coding Plan endpoint.
Saving credentials sends a short non-thinking request to X2.6-4B; it requires
access to that model and may consume quota. No `/models` discovery is needed.

This is an unsigned community package until Marketplace review. Installation
depends on your Dify administrator's plugin policy.

## Try a conversation

Select **Spark X2.6-4B**, set **Thinking mode** to `disabled`, and ask
"List three ways to reduce water use in a garden." Then ask "Which of these
would work on a balcony?" to check that the app passes conversation history.
Switch to **Spark X2.6** and enable thinking to compare the responses.

## Model controls

- **Thinking mode:** `enabled`, `disabled`, or `auto`, sent as `thinking.type`.
  The service defaults to enabled when no value is supplied. Choose disabled
  for a short answer with a small budget. This plugin does not claim Chat API
  reasoning-effort tiers.
- **Max tokens:** the UI suggests 8192; an explicit value is sent unchanged as
  `max_completion_tokens`. It includes reasoning and the final answer. When
  omitted by a caller, the service default applies. The API enforces the actual
  model limit. A budget exhausted by reasoning may leave no final answer.
- Temperature and top_p are not adjustable for these models. They are omitted
  from requests, including when supplied by auxiliary callers.
- Reasoning is displayed separately using Dify's `<think>` convention. The
  plugin marks its own generated reasoning blocks so ordinary text containing
  `<think>` is preserved in conversation history.
- Function tools support streaming and non-streaming responses and subsequent
  tool-result messages. Tool execution remains Dify's responsibility.

Only text input/output is declared. Vision, audio, Responses API, built-in web
search and native JSON Schema output are not exposed by this version. Pricing
metadata is not declared; Dify's displayed cost is not a billing estimate.

## Development

Use Python 3.12 and the locked environment:

```sh
uv sync --frozen
uv run pytest -q
dify plugin package .
```

The tests mock transport and never require credentials. They cover request
parameters, credential probes, conversation and tool history, reasoning output,
usage, truncation and error propagation. Real model checks belong in a separate
local acceptance environment; do not put credentials or their reports in a package.

No Dify Runtime or SDK changes are required. The adapter builds on the Dify SDK
`OAICompatLargeLanguageModel` and keeps provider-specific behavior in the plugin.

## Source and support

View the [source repository](https://github.com/bltang66/dify-sparkmaas)
or [open an issue](https://github.com/bltang66/dify-sparkmaas/issues)
to contact the maintainer. Remove credentials and private conversation data
before sharing a bug report.

This community integration is not an official iFLYTEK or Dify release.

## References

- [Spark model square](https://spark-model.xf-yun.com/modelSquare)
- [Spark X2.6 model documentation](https://maas.xfyun.cn/doc/guide/2%E3%80%81%E6%A8%A1%E5%9E%8B%E4%BB%8B%E7%BB%8D/2.1.1%20Spark-X2.6.html)
- [Chat API documentation](https://maas.xfyun.cn/doc/guide/3%E3%80%81API%20%E6%8E%A5%E5%8F%A3/3.1%20%E6%98%9F%E7%81%AB%E6%A8%A1%E5%9E%8B%20API/3.1.1%20Chat.html)
- [Privacy policy](PRIVACY.md)
