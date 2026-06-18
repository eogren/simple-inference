from collections.abc import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import EventSourceResponse

from engine.engine import Engine, RequestHandle

app = FastAPI()
engine = Engine()


def build_is_disconnected_fn(request: Request) -> Callable[[], Awaitable[bool]]:
    async def is_disconnected() -> bool:
        return await request.is_disconnected()

    return is_disconnected


@app.get("/")
async def root(
    request: Request, prompt: str, response_class=EventSourceResponse
) -> EventSourceResponse:
    handle: RequestHandle = await engine.enqueue(
        prompt, build_is_disconnected_fn(request)
    )

    async def stream() -> AsyncIterator[str]:
        async for event in handle:
            event_name = event.type
            event_data = event.data.replace("\n", "\\n")
            yield f"event: {event_name}\ndata: {event_data}\n\n"

    return EventSourceResponse(stream())
