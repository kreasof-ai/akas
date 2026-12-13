"""HTTP streaming over an Engine; factories own model and device setup."""

import asyncio
from dataclasses import dataclass, field
from contextlib import contextmanager
import json
from threading import Event, Thread
from typing import Callable

from akas.engine import Engine
from akas.serving.completions import Completion, chat_tokens, prompt_ids


@dataclass
class Service:
    """Yield from a factory context manager on the engine's owner thread.

    encode returns plain token IDs without adding special tokens. Factories
    supply truthful model metadata and close resources when the context exits.
    """

    engine: Engine
    encode: Callable[[str], list[int]] | None = None
    metadata: dict = field(default_factory=dict)
    decode: Callable[[list[int]], str] | None = None
    chat: Callable[[list[dict]], list[int]] | None = None
    eos: int | None = None

    def __post_init__(self):
        model = getattr(self.engine.model, "target", self.engine.model)
        tokenizer = getattr(getattr(model, "checkpoint", None), "tokenizer", None)
        if tokenizer is not None:
            if self.encode is None:
                self.encode = lambda text: tokenizer.encode(text, add_bos=False)
            if self.decode is None:
                self.decode = lambda ids: tokenizer.decode(ids, skip_special=True)
            if self.chat is None and getattr(tokenizer, "generation_prefix", None):
                self.chat = lambda messages: chat_tokens(tokenizer, messages)
            if self.eos is None:
                self.eos = getattr(tokenizer, "eos", None)

    @property
    def model_id(self):
        return self.metadata.get("model") or "akas"


@contextmanager
def service(
    *,
    definition,
    checkpoint,
    bundle,
    provider="cuda",
    device=0,
    config=None,
    scheduler=None,
    cache=None,
    model_id=None,
):
    """Open a compiled token program on the server's owner thread."""
    from importlib import import_module
    import tensor
    from akas.config import EngineConfig

    if isinstance(definition, str):
        module, name = definition.split(":")
        definition = getattr(import_module(module), name)
    with tensor.Device(device, provider=provider) as gpu:
        with Engine.from_checkpoint(
            definition,
            checkpoint,
            bundle,
            gpu,
            config=EngineConfig(**(scheduler or {})),
            cache=cache,
            **(config or {}),
        ) as engine:
            yield Service(
                engine,
                metadata=dict(
                    model=model_id or definition.__name__,
                    provider=provider,
                    kv_dtype=engine.model.program.get("model_options", {}).get(
                        "kv_dtype"
                    ),
                ),
            )


class _Worker:
    def __init__(self, factory):
        self.factory = factory
        self.service = None
        self.failure = None
        self.requests = {}
        self.stopped = Event()

    def unavailable_reason(self):
        return self.failure or ("server stopped" if self.stopped.is_set() else None)

    def track(self, request):
        request.channel = asyncio.Queue()
        self.requests[id(request)] = request

    def cancel(self, request):
        request.cancelled.set()
        self.requests.pop(id(request), None)

    async def start(self, app):
        loop = asyncio.get_running_loop()
        ready = loop.create_future()

        def publish(events):
            def deliver():
                for request, event in events:
                    if not request.cancelled.is_set():
                        request.channel.put_nowait(event)

            loop.call_soon_threadsafe(deliver)

        def initialized():
            if not ready.done():
                ready.set_result(None)

        def failed(error):
            self.failure = str(error)
            if not ready.done():
                ready.set_exception(error)
            for request in self.requests.values():
                request.channel.put_nowait(dict(error=str(error)))

        def run():
            try:
                with self.factory() as service:
                    self.service = service
                    engine = service.engine
                    engine.scheduler.publish = publish
                    try:
                        if self.stopped.is_set():
                            return
                        loop.call_soon_threadsafe(initialized)
                        engine.run()
                    finally:
                        engine.close()
            except BaseException as error:
                loop.call_soon_threadsafe(failed, error)

        self.thread = Thread(target=run, daemon=True)
        self.thread.start()
        try:
            await ready
        except BaseException:
            await self.close(app)
            raise

    async def close(self, app):
        self.stopped.set()
        for request in self.requests.values():
            request.cancelled.set()
            request.channel.put_nowait(dict(error="server stopped"))
        if self.service is not None:
            self.service.engine.scheduler.stopped.set()
        await asyncio.to_thread(self.thread.join)


def create_app(factory):
    """Serve any factory yielding Service, using the shared Engine scheduler.

    Model resources are created, run and closed on one worker thread. HTTP
    handlers only enqueue requests and consume events on the asyncio loop.
    Generation is greedy and length bounded, with optional EOS termination.
    """
    from aiohttp import web

    worker = _Worker(factory)
    app = web.Application(client_max_size=8 * 1024**2)
    app.on_startup.append(worker.start)
    app.on_shutdown.append(worker.close)

    def available():
        if reason := worker.unavailable_reason():
            raise web.HTTPServiceUnavailable(text=reason)
        return worker.service

    async def payload(request):
        try:
            data = await request.json()
        except (ValueError, UnicodeError):
            raise web.HTTPBadRequest(text="requires a JSON object")
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text="requires a JSON object")
        return data

    async def health(request):
        failed = bool(worker.unavailable_reason())
        return web.json_response(
            dict(status="failed" if failed else "ok"), status=503 if failed else 200
        )

    async def info(request):
        service = available()
        engine = service.engine
        model = engine.model
        cache = engine.cache
        return web.json_response(
            {
                **service.metadata,
                "engine": "tensor",
                "capacity": model.capacity,
                "context": model.context,
                "vocab": model.config.vocab,
                "speculative": hasattr(model, "decode_many"),
                "stats": engine.scheduler.stats,
                "cache_stats": (
                    engine.cache.stats if engine.cache is not None else None
                ),
                "cache_bytes": cache.residency()
                if hasattr(cache, "residency")
                else None,
                "speculation_stats": getattr(model, "stats", None),
            }
        )

    async def tokenize(request):
        service = available()
        if service.encode is None:
            raise web.HTTPNotImplemented(text="this service accepts token IDs only")
        data = await payload(request)
        try:
            tokens = prompt_ids(service, data, "messages" in data)
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error))
        return web.json_response(dict(tokens=tokens))

    async def detokenize(request):
        service = available()
        if service.decode is None:
            raise web.HTTPNotImplemented(text="text decoding unavailable")
        ids = (await payload(request)).get("tokens")
        if not isinstance(ids, list) or any(
            type(i) is not int or not 0 <= i < service.engine.model.config.vocab
            for i in ids
        ):
            raise web.HTTPBadRequest(text="invalid token IDs")
        return web.json_response(dict(prompt=service.decode(ids)))

    async def models(request):
        service = available()
        model = dict(
            id=service.model_id,
            object="model",
            created=0,
            owned_by="akas",
            max_model_len=service.engine.model.context,
        )
        return web.json_response(dict(object="list", data=[model]))

    async def metrics(request):
        engine = available().engine
        counters = {
            f"scheduler_{k}": v
            for k, v in engine.scheduler.stats.items()
            if type(v) is int
        }
        if engine.cache is not None:
            counters.update(
                {
                    f"cache_{k}": v
                    for k, v in engine.cache.stats.items()
                    if type(v) is int
                }
            )
            if hasattr(engine.cache, "residency"):
                counters.update(
                    {f"cache_{k}_bytes": v for k, v in engine.cache.residency().items()}
                )
        return web.Response(
            text="".join(f"akas_{k} {v}\n" for k, v in counters.items())
        )

    def invalid(message, status=400):
        return web.json_response(
            dict(
                error=dict(
                    message=str(message),
                    type="invalid_request_error",
                    param=None,
                    code=status,
                )
            ),
            status=status,
        )

    async def generate(request):
        service = available()
        native = request.path == "/generate"
        chat = request.path == "/v1/chat/completions"
        try:
            data = await payload(request)
            if native:
                sampling = data.get("sampling_params", {})
                if (
                    not isinstance(sampling, dict)
                    or set(sampling)
                    - {
                        "max_new_tokens",
                        "temperature",
                        "ignore_eos",
                        "stop_token_ids",
                        "top_p",
                        "n",
                    }
                    or sampling.get("temperature", 0) != 0
                    or sampling.get("top_p", 1) != 1
                    or sampling.get("n", 1) != 1
                ):
                    raise ValueError("requires greedy generation")
                if ("text" in data) == ("input_ids" in data):
                    raise ValueError("provide either text or input_ids")
                prompt = data.get("input_ids")
                if "text" in data:
                    if not isinstance(data["text"], str):
                        raise ValueError("text must be a string")
                    prompt = prompt_ids(service, {"prompt": data["text"]}, False)
                if not isinstance(prompt, list):
                    raise ValueError("input_ids must be a list")
                stream = data.get("stream", True)
                limit = sampling.get("max_new_tokens", 256)
            else:
                if data.get("model", service.model_id) != service.model_id:
                    return invalid("unknown model", 404)
                completion = Completion(service, data, chat=chat)
                prompt = prompt_ids(service, data, chat)
                limit, stream, sampling = completion.limit, completion.stream, data
            ignore = sampling.get("ignore_eos", False)
            if type(ignore) is not bool or type(stream) is not bool:
                raise ValueError("stream and ignore_eos must be boolean")
            if not ignore and service.eos is None and native:
                raise ValueError("requires ignore_eos=true without an EOS token")
            stops = sampling.get("stop_token_ids", [])
            if not isinstance(stops, list):
                raise ValueError("stop_token_ids must be a list")
            if not ignore and service.eos is not None:
                stops = [*stops, service.eos]
            item = service.engine.submit(prompt, max_tokens=limit, stop_token_ids=stops)
        except web.HTTPBadRequest as error:
            return invalid(error.text)
        except (ValueError, TypeError) as error:
            return invalid(error)
        except RuntimeError as error:
            raise web.HTTPServiceUnavailable(text=str(error))
        worker.track(item)
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        try:
            if stream:
                await response.prepare(request)
            while True:
                event = await item.channel.get()
                done = event.get("error") or event.get("meta_info", {}).get(
                    "finish_reason"
                )
                if not stream and not done:
                    continue
                if event.get("error"):
                    if not stream:
                        return invalid(event["error"], 500)
                    bodies = [event]
                elif native:
                    event["meta_info"]["queue_seconds"] = (
                        item.dequeued_at - item.submitted_at
                    )
                    event["meta_info"]["admission_seconds"] = (
                        item.admitted_at - item.dequeued_at
                    )
                    if service.decode is not None and data.get("return_text", True):
                        ids = event["output_ids"]
                        event["text"] = service.decode(
                            ids[:-1] if done and done["type"] == "stop" else ids
                        )
                    bodies = [event]
                else:
                    bodies = completion.response(event)
                if not stream:
                    return web.json_response(bodies[0])
                for body in bodies:
                    await response.write(
                        (
                            "data: " + json.dumps(body, separators=(",", ":")) + "\n\n"
                        ).encode()
                    )
                if done:
                    break
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response
        finally:
            worker.cancel(item)

    app.router.add_get("/health", health)
    app.router.add_get("/server_info", info)
    app.router.add_get("/get_server_info", info)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/tokenize", tokenize)
    app.router.add_post("/detokenize", detokenize)
    app.router.add_post("/generate", generate)
    app.router.add_post("/v1/completions", generate)
    app.router.add_post("/v1/chat/completions", generate)
    return app
