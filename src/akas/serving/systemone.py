"""Serve independent JSON decisions on a single device owner thread."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack


def create_app(factory):
    """Factories yield a service with model, batch_size and predict_many."""
    from aiohttp import web

    queue = asyncio.Queue(maxsize=128)
    service = None

    async def dispatch(pool):
        loop = asyncio.get_running_loop()
        while True:
            pending = [await queue.get()]
            # Let the rest of an arriving burst join the first row. Otherwise
            # four requests can cost a one-row launch plus a padded four-row launch.
            if len(pending) < service.batch_size:
                try:
                    async with asyncio.timeout(0.001):
                        while len(pending) < service.batch_size:
                            pending.append(await queue.get())
                except TimeoutError:
                    pass
            live = [
                (payload, future) for payload, future in pending if not future.done()
            ]
            if not live:
                continue
            payloads, futures = zip(*live)
            try:
                results = await loop.run_in_executor(
                    pool, service.predict_many, payloads
                )
                if len(results) != len(live):
                    raise RuntimeError("incorrect decision response count")
            except Exception as exc:
                for future in futures:
                    if not future.done():
                        future.set_exception(exc)
                continue
            for future, result in zip(futures, results):
                if not future.done():
                    future.set_result(result)

    async def lifecycle(app):
        nonlocal service
        loop = asyncio.get_running_loop()
        stack = ExitStack()
        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="akas-decision"
        ) as pool:
            try:
                service = await loop.run_in_executor(
                    pool, lambda: stack.enter_context(factory())
                )
                worker = asyncio.create_task(dispatch(pool))
                try:
                    yield
                finally:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
            finally:
                await loop.run_in_executor(pool, stack.close)

    async def predict(request):
        try:
            payload = await request.json()
        except (ValueError, RecursionError):
            raise web.HTTPBadRequest(text="invalid JSON") from None
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="expected a JSON object")
        future = asyncio.get_running_loop().create_future()
        try:
            queue.put_nowait((payload, future))
        except asyncio.QueueFull:
            raise web.HTTPServiceUnavailable(text="decision queue full") from None
        result = await future
        if isinstance(result, ValueError):
            return web.json_response({"error": str(result)}, status=400)
        return web.json_response(result)

    async def models(request):
        return web.json_response(
            {"object": "list", "data": [{"id": service.model, "object": "model"}]}
        )

    async def health(request):
        return web.json_response({"status": "ok"})

    app = web.Application(client_max_size=8 * 1024**2)
    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/systemone", predict)
    return app
