import logging
from collections.abc import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import EventSourceResponse
from pydantic import BaseModel, Field

from engine.engine import Engine, RequestHandle
from sampler import SamplingParams

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

app = FastAPI()
engine = Engine()


class GenerateRequest(BaseModel):
    prompt: str
    # NOTE: not yet honored by the engine — accepted for forward compatibility
    # so clients can send it without a 422. Wiring it through is a separate task.
    max_tokens: int | None = None

    # Sampling knobs — forwarded to the engine's sampler. Defaults mirror
    # SamplingParams (temperature 1.0, top-k/top-p disabled, nondeterministic).
    temperature: float = Field(default=1.0, ge=0.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None

    def sampling_params(self) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            seed=self.seed,
        )


def build_is_disconnected_fn(request: Request) -> Callable[[], Awaitable[bool]]:
    async def is_disconnected() -> bool:
        return await request.is_disconnected()

    return is_disconnected


@app.post("/")
async def root(
    request: Request, body: GenerateRequest, response_class=EventSourceResponse
) -> EventSourceResponse:
    handle: RequestHandle = await engine.enqueue(
        body.prompt,
        build_is_disconnected_fn(request),
        params=body.sampling_params(),
    )

    async def stream() -> AsyncIterator[str]:
        async for event in handle:
            event_name = event.type
            event_data = event.data.replace("\n", "\\n")
            yield f"event: {event_name}\ndata: {event_data}\n\n"

    return EventSourceResponse(stream())
