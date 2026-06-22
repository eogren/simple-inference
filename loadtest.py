#!/usr/bin/env python3
"""Open-loop load generator for the inference server.

Arrivals follow a Poisson process: inter-arrival times are exponential with
mean 1/rate. Requests are launched on schedule regardless of whether earlier
ones have finished (open loop), so the number of in-flight requests is an
emergent property of the offered load and the server's capacity — which is
exactly what we want to measure against.

Each completed request is recorded as one row. We persist raw per-request rows
(JSONL) rather than pre-aggregated buckets so that every aggregation — time
windows, latency-vs-concurrency, percentiles — can be computed after the fact
without re-running the test.
"""

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass

import httpx


@dataclass
class RequestResult:
    # Wall-clock (epoch) and monotonic send time. epoch is for human-readable
    # logs; monotonic (perf_counter) is what all latencies are derived from.
    send_epoch: float
    send_time: float
    inflight_at_send: int  # open requests at the moment this one launched (incl. self)

    status: str  # "ok" | "error" | "timeout" | "connect_error"
    ttfb: float | None = None  # send -> first token event, seconds
    total_latency: float | None = None  # send -> done/last byte, seconds
    n_tokens: int = 0
    error: str | None = None


def parse_sse_data(line: str) -> str:
    """Strip the `data:` prefix per SSE spec and reverse the server's newline
    escaping (the server replaces literal "\\n" with "\\\\n")."""
    data = line[len("data:") :]
    if data.startswith(" "):
        data = data[1:]
    return data.replace("\\n", "\n")


class LoadTester:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.results: list[RequestResult] = []
        self.inflight = 0
        # Vary the seed deterministically if requested, for reproducible runs.
        self.rng = random.Random(args.seed)

    def _request_body(self) -> dict[str, object]:
        body: dict[str, object] = {"prompt": self.args.prompt}
        if self.args.max_tokens is not None:
            # NOTE: server-side support for this param is assumed but not yet
            # implemented — it will be added separately.
            body["max_tokens"] = self.args.max_tokens
        return body

    async def _one_request(self, client: httpx.AsyncClient) -> None:
        self.inflight += 1
        result = RequestResult(
            send_epoch=time.time(),
            send_time=time.perf_counter(),
            inflight_at_send=self.inflight,
            status="ok",
        )
        try:
            async with client.stream(
                "POST", self.args.url, json=self._request_body()
            ) as response:
                response.raise_for_status()
                event_type = "message"
                async for line in response.aiter_lines():
                    if line.startswith("event:"):
                        event_type = line[len("event:") :].strip()
                    elif line.startswith("data:"):
                        data = parse_sse_data(line)
                        now = time.perf_counter()
                        if event_type == "token":
                            if result.ttfb is None:
                                result.ttfb = now - result.send_time
                            result.n_tokens += 1
                        elif event_type == "done":
                            result.total_latency = now - result.send_time
                            break
                        elif event_type == "error":
                            result.status = "error"
                            result.error = data
                            break
        except httpx.TimeoutException as exc:
            result.status = "timeout"
            result.error = str(exc)
        except httpx.ConnectError as exc:
            result.status = "connect_error"
            result.error = str(exc)
        except httpx.HTTPStatusError as exc:
            result.status = "error"
            result.error = f"HTTP {exc.response.status_code}"
        finally:
            self.inflight -= 1
            self.results.append(result)

    async def run(self) -> None:
        timeout = httpx.Timeout(self.args.timeout, read=None)
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
        deadline = time.perf_counter() + self.args.duration
        tasks: list[asyncio.Task[None]] = []
        launched = 0

        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            while time.perf_counter() < deadline:
                tasks.append(asyncio.create_task(self._one_request(client)))
                launched += 1
                # Exponential inter-arrival time => Poisson arrivals.
                await asyncio.sleep(self.rng.expovariate(self.args.rate))

            print(
                f"\nArrival window closed: launched {launched} requests "
                f"in {self.args.duration:.0f}s "
                f"(target rate {self.args.rate:.2f}/s). "
                f"Draining {self.inflight} in-flight..."
            )
            # Open loop: requests launched on schedule may still be running.
            await asyncio.gather(*tasks)

    def write_results(self) -> None:
        if not self.args.output:
            return
        with open(self.args.output, "w") as f:
            for r in self.results:
                f.write(json.dumps(asdict(r)) + "\n")
        print(f"Wrote {len(self.results)} rows to {self.args.output}")

    def print_summary(self) -> None:
        n = len(self.results)
        ok = [r for r in self.results if r.status == "ok"]
        errors = n - len(ok)
        print(f"\n{'=' * 48}\nSummary")
        print(f"{'=' * 48}")
        print(f"  requests:     {n}")
        print(f"  ok:           {len(ok)}")
        print(f"  errors:       {errors} ({errors / n:.1%})" if n else "  errors: 0")
        if ok:
            max_inflight = max(r.inflight_at_send for r in self.results)
            print(f"  peak inflight: {max_inflight}")
            _print_percentiles("ttfb (s)", [r.ttfb for r in ok if r.ttfb is not None])
            _print_percentiles(
                "total (s)",
                [r.total_latency for r in ok if r.total_latency is not None],
            )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def _print_percentiles(label: str, vals: list[float]) -> None:
    if not vals:
        print(f"  {label}: (no data)")
        return
    s = sorted(vals)
    p50 = _percentile(s, 0.50)
    p90 = _percentile(s, 0.90)
    p99 = _percentile(s, 0.99)
    print(
        f"  {label}: "
        f"p50={p50:.3f} p90={p90:.3f} p99={p99:.3f} "
        f"min={s[0]:.3f} max={s[-1]:.3f}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8000", help="server base URL")
    p.add_argument("--rate", type=float, default=2.0, help="arrival rate, requests/sec")
    p.add_argument(
        "--duration", type=float, default=30.0, help="arrival window, seconds"
    )
    p.add_argument("--prompt", default="Tell me a short story.", help="prompt to send")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="force number of tokens to generate (server support assumed)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="connect/write timeout seconds (read is unbounded for streaming)",
    )
    p.add_argument(
        "--output",
        default="loadtest_results.jsonl",
        help="JSONL output path ('' to disable)",
    )
    p.add_argument(
        "--seed", type=int, default=None, help="RNG seed for reproducibility"
    )
    return p.parse_args()


async def amain() -> None:
    args = parse_args()
    tester = LoadTester(args)
    print(
        f"Open-loop load test -> {args.url} "
        f"@ {args.rate}/s for {args.duration}s "
        f"(max_tokens={args.max_tokens})"
    )
    try:
        await tester.run()
    except KeyboardInterrupt:
        print("\n[interrupted] reporting partial results")
    tester.print_summary()
    tester.write_results()


if __name__ == "__main__":
    asyncio.run(amain())
