# Privacy policy

This community plugin sends prompts, conversation history, enabled function tool
definitions, tool results and requested model parameters to iFLYTEK Spark MaaS
at `maas-api.cn-huabei-1.xf-yun.com` over HTTPS. When Dify supplies an end-user
identifier, it is sent as the API's `user` field. Requests use the API key supplied
through Dify's credential management and may consume the user's MaaS quota.

Saving the provider credential sends a short test prompt to Spark X2.6-4B.
The API key is used in the Authorization header for authentication. The plugin
does not read credential files, persist keys, add analytics, or send data to the
plugin maintainer. It redacts the supplied credential from surfaced API errors.

Responses and usage information are returned to Dify. Dify's application,
conversation and logging settings govern subsequent storage. iFLYTEK's own
[service terms](https://www.xfyun.cn/doc/policy/agreement.html) and
[privacy policy](https://www.xfyun.cn/doc/policy/privacy.html) govern processing
by the model provider.
Do not send content you are not authorized to share with that provider.

The plugin does not execute tool functions or arbitrary commands, access local
files on behalf of a prompt, or allow a custom destination URL. Dify controls
any tools attached to an application.

Maintainer: [bltang66](https://github.com/bltang66).
