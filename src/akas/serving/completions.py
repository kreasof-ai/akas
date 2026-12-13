"""Greedy OpenAI completion requests and incremental SSE response bodies."""

import time
from uuid import uuid4


def chat_tokens(tokenizer, messages):
    """ChatML text roles using the checkpoint's own generation prefix."""
    if (
        not tokenizer.generation_prefix
        or not {"<|im_start|>", "<|im_end|>"} <= tokenizer.special.keys()
    ):
        raise ValueError("this tokenizer requires an explicit chat formatter")
    ids = [] if tokenizer.bos is None else [tokenizer.bos]
    for message in messages:
        role, content = message["role"], message["content"]
        ids.append(tokenizer.special["<|im_start|>"])
        ids.extend(tokenizer.encode(role + "\n" + content, add_bos=False))
        ids.append(tokenizer.special["<|im_end|>"])
        ids.extend(tokenizer.encode("\n", add_bos=False))
    ids.extend(
        tokenizer.encode(tokenizer.generation_prefix, add_bos=False, parse_special=True)
    )
    return ids


def prompt_ids(service, data, chat):
    if chat:
        messages = data.get("messages")
        if (
            not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(m, dict)
                or m.get("role") not in ("system", "user", "assistant", "tool")
                or not isinstance(m.get("content"), str)
                or set(m) - {"role", "content"}
                for m in messages
            )
        ):
            raise ValueError("expected a list of role/content text messages")
        if service.chat is None:
            raise ValueError("chat formatting is unavailable")
        return service.chat(messages)
    prompt = data.get("prompt")
    if isinstance(prompt, str) and service.encode is not None:
        return service.encode(prompt)
    if not isinstance(prompt, list):
        raise ValueError("expected text or one token ID sequence")
    return prompt


class Completion:
    """Translate cumulative engine events to one response or text deltas."""

    def __init__(self, service, data, *, chat):
        self.chat = chat
        self.model = service.model_id
        self.decode = service.decode
        if self.decode is None:
            raise ValueError("text decoding is unavailable")
        self.stream = data.get("stream", False)
        options = data.get("stream_options") or {}
        if (
            type(self.stream) is not bool
            or not isinstance(options, dict)
            or set(options) - {"include_usage"}
            or type(options.get("include_usage", False)) is not bool
        ):
            raise ValueError("invalid streaming options")
        self.include_usage = options.get("include_usage", False)
        if (
            data.get("temperature", 0) != 0
            or data.get("n", 1) != 1
            or data.get("top_p", 1) != 1
            or data.get("presence_penalty", 0) != 0
            or data.get("frequency_penalty", 0) != 0
            or data.get("stop")
            or data.get("logprobs") is not None
            or data.get("echo")
            or data.get("tools")
            or data.get("response_format")
            or data.get("logit_bias")
        ):
            raise ValueError("only a single greedy text completion is supported")
        if "max_tokens" in data and "max_completion_tokens" in data:
            raise ValueError("provide only one completion length")
        self.limit = data.get("max_completion_tokens", data.get("max_tokens", 16))
        self.created = int(time.time())
        self.id = ("chatcmpl-" if chat else "cmpl-") + uuid4().hex
        self.previous = ""
        self.first = True

    def response(self, event):
        meta = event["meta_info"]
        finish = (meta["finish_reason"] or {}).get("type")
        ids = event["output_ids"]
        text = self.decode(ids[:-1] if finish == "stop" else ids)
        if self.stream and not finish:
            # A byte-level tokenizer can split one Unicode character across
            # events. Wait for the next event before publishing a trailing U+FFFD.
            text = text.rstrip("\ufffd")
        delta = text[len(self.previous) :]
        self.previous = text
        choice = dict(index=0, finish_reason=finish, logprobs=None)
        if self.chat:
            message = dict(content=delta)
            if self.first:
                message["role"] = "assistant"
            choice["delta" if self.stream else "message"] = message
        else:
            choice["text"] = delta
        self.first = False
        kind = "chat.completion" if self.chat else "text_completion"
        if self.stream and self.chat:
            kind += ".chunk"
        body = dict(
            id=self.id,
            created=self.created,
            object=kind,
            model=self.model,
            choices=[choice],
        )
        if self.stream and self.include_usage:
            body["usage"] = None
        if finish and (not self.stream or self.include_usage):
            usage = dict(
                prompt_tokens=meta["prompt_tokens"],
                completion_tokens=meta["completion_tokens"],
                total_tokens=meta["prompt_tokens"] + meta["completion_tokens"],
                prompt_tokens_details=dict(cached_tokens=meta["cached_tokens"]),
            )
            if self.stream:
                return [body, dict(body, choices=[], usage=usage)]
            body["usage"] = usage
        return [body]
