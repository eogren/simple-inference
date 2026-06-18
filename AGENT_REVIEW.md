# Engine Review

Review of the rev-1 inference engine (`engine/engine.py`) and CLI client (`client.py`).

Overall the structure is sound: queue → single worker loop → per-request handles → SSE
streaming, with clean request/cancellation plumbing. The items below are what to address,
roughly in priority order.

## Big one: no batching (co-equal with KV cache)

The worker loop runs one `model.generate()` per active request, sequentially:

```python
for req, is_disconnected in self._active_requests.values():
    output_ids = await asyncio.to_thread(model.generate, input_tokens, ...)
```

With N active requests this is **N sequential forward passes per step** — two concurrent
users each get ~half throughput, and per-step latency grows linearly with load. On a single
GPU the fix is to stack all active sequences into **one batched forward pass** (a `[N, seq]`
batch), i.e. continuous batching. This is where KV cache naturally plugs in, so treat
"batched decode + KV cache" as one work item rather than two.

## Drop `model.generate()` for the decode loop

`generate(max_new_tokens=1, do_sample=True)` is called once per token. `generate()` rebuilds
the `GenerationConfig`, logits processors, and stopping criteria on every call — significant
overhead relative to a 0.5B single-token forward. Use the raw path instead:

```python
logits = model(input_ids, past_key_values=cache).logits[:, -1]
next_id = sample(logits)
```

This is cheaper and is the natural seam to thread `past_key_values` through for KV caching.
It also avoids re-running prefill every step (the current ~50–60ms/step is mostly O(n)
reprocessing of the whole sequence).

## Real latent bug: `assistant_begin` not counted in size/cap math

In `tokenize_impl`:

```python
if len(tokens) + header_len + footer_len > context_length:        # missing assistant_len
tensor_length = min(len(tokens) + max_new_tokens + header_len + footer_len, context_length)  # missing assistant_len
```

The tensor is then written as `header + tokens + footer + assistant_begin`, so `assistant_len`
(3 tokens) silently eats into the `max_new_tokens` budget and the context-length guard is off
by `assistant_len`. Harmless today (512 ≫ 3) but wrong at the context limit. Add `assistant_len`
to both expressions.

## Minor

- **Per-token `print()`** (`Got new token ...`) — noisy and does real I/O on the hot path.
  Move to debug logging.
- **`do_sample=True`** with no temperature/top_p/seed — fine for now, but sampling params
  should eventually be per-request (they belong on `RequestHandle`).
- **`is_disconnected()`** is awaited per-request per-step — fine, just noting it's an `await`
  in the hot loop.

## Already fixed this session

- **Missing spaces in output** — the CLI client was calling `.strip()` on SSE `data:` lines,
  which removed the leading space that is part of each token. Now strips only the single SSE
  delimiter space. (The tokenizer was never at fault.)
- **Runaway generation / no EOS** — raw prompts weren't wrapped in ChatML, so the model never
  emitted `<|im_end|>`. Prompts are now framed with `<|im_start|>user … <|im_end|>` +
  `<|im_start|>assistant`.
- **Out-of-bounds crash at max tokens** — added a `buf.n_tokens >= len(buf.tensor)` guard that
  cleanly finishes the request instead of indexing past the tensor.
- **Turn-injection via user content** — `add_special_tokens=False` does *not* stop the
  tokenizer from recognizing `<|im_start|>`/`<|im_end|>` strings in user input. Added
  `split_special_tokens=True` so control strings in the prompt tokenize as inert text, while
  the structural framing still uses the real special-token IDs.
