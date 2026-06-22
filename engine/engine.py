import asyncio
import logging
import time
import traceback
import uuid
from asyncio import QueueEmpty
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sampler import SamplingParams, sample

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype="auto", device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer is None:
    raise RuntimeError("Failed to load tokenizer")
if model is None:
    raise RuntimeError("Failed to load model")


IsDisconnectedFn = Callable[[], Awaitable[bool]]

tokenize_sem = asyncio.Semaphore(8)
start_token = tokenizer.added_tokens_encoder["<|im_start|>"]
end_token = tokenizer.added_tokens_encoder["<|im_end|>"]

turn_begin = torch.tensor(
    tokenizer("<|im_start|>user\n")["input_ids"], dtype=torch.long
)
turn_end = torch.tensor(tokenizer("<|im_end|>\n")["input_ids"], dtype=torch.long)
assistant_begin = torch.tensor(
    tokenizer("<|im_start|>assistant\n")["input_ids"], dtype=torch.long
)

logger = logging.getLogger(__name__)


def get_context_length(model, tokenizer=None) -> int:
    cfg = model.config

    # Most common for GPT/BERT-style absolute position models
    if hasattr(cfg, "max_position_embeddings"):
        return cfg.max_position_embeddings

    # Some models/configs use other names
    for attr in [
        "n_positions",
        "max_sequence_length",
        "seq_length",
        "context_length",
    ]:
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))

    # Tokenizer fallback
    if tokenizer is not None:
        value = getattr(tokenizer, "model_max_length", None)

        # HF sometimes uses a giant sentinel value when "unknown/unbounded"
        if value is not None and value < 10**20:
            return int(value)

    raise ValueError("Couldn't find context length!")


context_length = get_context_length(model, tokenizer)


def tokenize_impl(prompt: str, max_new_tokens: int) -> tuple[torch.Tensor, int]:
    """Tokenize an incomining prompt. Should return a torch.Tensor that holds
    the incoming tokens plus enough padding to do generation. Returns the tensor
    plus the number of 'allocated' tokens in it."""

    # split_special_tokens=True forces any ChatML control strings in the user
    # prompt (e.g. "<|im_start|>") to tokenize as ordinary text rather than the
    # real special-token IDs, preventing turn-injection. add_special_tokens=False
    # alone does NOT do this — it only suppresses auto-added BOS/EOS.
    tokenized = tokenizer(prompt, add_special_tokens=False, split_special_tokens=True)
    tokens = tokenized["input_ids"]
    header_len = turn_begin.shape[0]
    footer_len = turn_end.shape[0]
    assistant_len = assistant_begin.shape[0]

    if len(tokens) + header_len + footer_len > context_length:
        raise ValueError("Tokens is >= context_length, can't continue")

    tensor_length = min(
        len(tokens) + max_new_tokens + header_len + footer_len, context_length
    )
    token_tensor = torch.zeros(tensor_length, dtype=torch.long)
    idx = 0

    token_tensor[idx:header_len] = turn_begin
    idx += header_len

    token_tensor[idx : idx + len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    idx += len(tokens)

    token_tensor[idx : idx + footer_len] = turn_end
    idx += footer_len

    token_tensor[idx : idx + assistant_len] = assistant_begin
    idx += assistant_len

    return (token_tensor.to(model.device), idx)


async def tokenize_async(prompt: str) -> tuple[torch.Tensor, int]:
    async with tokenize_sem:
        return await asyncio.to_thread(tokenize_impl, prompt, 512)


def generate_one_token(input_tokens: torch.Tensor, params: SamplingParams) -> int:
    """Run a single forward pass and sample one token id.

    ``input_tokens`` is shaped ``[1, seq_len]``. We take the logits at the last
    position and hand them to our sampler — this is where custom sampling (and
    eventually the CUDA kernel pipeline) replaces ``model.generate``'s built-in
    decoding. Blocking; call via ``asyncio.to_thread``.
    """
    with torch.no_grad():
        outputs = model(
            input_ids=input_tokens,
            attention_mask=torch.ones(input_tokens.shape, device=model.device),
        )
    next_token_logits = outputs.logits[0, -1, :]  # [vocab]
    return sample(next_token_logits, params)


@dataclass(frozen=True)
class StreamEvent:
    type: Literal["token", "done", "error"]
    data: str = ""


@dataclass
class TokenBuffer:
    tensor: torch.Tensor
    n_tokens: int


@dataclass
class RequestHandle:
    id: str
    _queue: asyncio.Queue[StreamEvent | None] = field(default_factory=asyncio.Queue)
    _done: asyncio.Event = field(default_factory=asyncio.Event)
    _cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    tokens: TokenBuffer | None = None
    params: SamplingParams = field(default_factory=SamplingParams)

    async def push(self, token: str) -> None:
        await self._queue.put(StreamEvent(type="token", data=token))

    async def finish(self) -> None:
        await self._queue.put(StreamEvent(type="done"))
        self._done.set()
        await self._queue.put(None)

    async def fail(self, exc: BaseException) -> None:
        await self._queue.put(StreamEvent(type="error", data=str(exc)))
        self._done.set()
        await self._queue.put(None)

    def cancel(self) -> None:
        self._cancelled.set()

    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def done(self) -> bool:
        return self._done.is_set()

    async def __aiter__(self) -> AsyncIterator[StreamEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item


eos_ids: set[int] = set()

gen_eos = model.generation_config.eos_token_id
if gen_eos is not None:
    eos_ids.update(gen_eos if isinstance(gen_eos, list) else [gen_eos])

if tokenizer.eos_token_id is not None:
    eos_ids.add(tokenizer.eos_token_id)


class Engine:
    _new_request_queue: asyncio.Queue[tuple[RequestHandle, IsDisconnectedFn]]
    _active_requests: dict[str, tuple[RequestHandle, IsDisconnectedFn]]
    _worker_task: asyncio.Task[None] | None

    def __init__(self) -> None:
        self._new_request_queue = asyncio.Queue(maxsize=1024)
        self._active_requests = {}
        self._worker_task = None

    def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def enqueue(
        self,
        prompt: str,
        is_disconnected: IsDisconnectedFn,
        params: SamplingParams | None = None,
    ) -> RequestHandle:
        self.start()
        tensor, n_tokens = await tokenize_async(prompt)
        tokens = TokenBuffer(tensor=tensor, n_tokens=n_tokens)
        logger.debug(f"Enqueuing tokens {tokens}")
        handle = RequestHandle(
            id=str(uuid.uuid4()),
            tokens=tokens,
            params=params or SamplingParams(),
        )
        self._new_request_queue.put_nowait((handle, is_disconnected))
        return handle

    async def _worker_loop(self) -> None:
        step = 0
        while True:
            new_requests = 0
            # If we have no active requests, just block until the front-end sends us one
            if len(self._active_requests) == 0:
                handle, is_disconnected = await self._new_request_queue.get()
                self._active_requests[handle.id] = (handle, is_disconnected)
                new_requests += 1

            # But if we have anything active:
            # 1. Check for new requests in the queue and drain it
            # 2. generate a new token for each pending request
            step += 1
            while True:
                try:
                    handle, is_disconnected = self._new_request_queue.get_nowait()
                    self._active_requests[handle.id] = (handle, is_disconnected)
                    new_requests += 1
                except QueueEmpty:  # noqa: PERF203
                    break

            pending_deletion = set()
            start_time = time.perf_counter()
            # First rev: really dumb version with no batching, auto generation,
            # and no KV caching
            for req, is_disconnected in self._active_requests.values():
                if await is_disconnected():
                    req.cancel()
                    pending_deletion.add(req.id)
                    continue

                try:
                    assert req.tokens is not None
                    buf = req.tokens
                    input_tokens = buf.tensor[: buf.n_tokens].unsqueeze(0)
                    # Forward pass + sampling is blocking; run it off the event
                    # loop. Sampling now goes through our own sampler rather
                    # than model.generate's built-in decoding.
                    new_token = await asyncio.to_thread(
                        generate_one_token, input_tokens, req.params
                    )
                    logger.debug(f"After forward pass, got new token {new_token}")
                    if new_token in eos_ids:
                        await req.finish()
                        pending_deletion.add(req.id)
                    else:
                        if buf.n_tokens >= len(buf.tensor):
                            await req.finish()
                            pending_deletion.add(req.id)
                            continue
                        buf.tensor[buf.n_tokens] = new_token
                        buf.n_tokens += 1
                        decoded = tokenizer.decode(
                            new_token,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        token_text = (
                            decoded if isinstance(decoded, str) else "".join(decoded)
                        )
                        if token_text:
                            await req.push(token_text)

                    # TODO handle eos
                    # await handle.finish()
                except BaseException as exc:
                    print(traceback.format_exc())
                    await req.fail(exc)

            for to_delete in pending_deletion:
                self._active_requests.pop(to_delete, None)

            end_time = time.perf_counter()
            logger.info(
                f"Step {step} new_requests={new_requests} elapsed={(end_time - start_time):.3f} seconds"
            )  # finally:
            # self._queue.task_done()
