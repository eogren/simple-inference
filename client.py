#!/usr/bin/env python3
"""Simple CLI client for the inference server."""

import sys

import httpx

BASE_URL = "http://localhost:8000"


def stream_prompt(prompt: str) -> None:
    with httpx.Client(timeout=None) as client:
        with client.stream("GET", BASE_URL, params={"prompt": prompt}) as response:
            response.raise_for_status()
            event_type = "message"
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event_type = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    # Per the SSE spec, strip exactly one leading space after
                    # the colon (the field delimiter) — not the token's own
                    # whitespace, which is significant.
                    data = line[len("data:"):]
                    if data.startswith(" "):
                        data = data[1:]
                    data = data.replace("\\n", "\n")
                    if event_type == "token":
                        print(data, end="", flush=True)
                    elif event_type == "done":
                        print()
                        return
                    elif event_type == "error":
                        print(f"\n[error] {data}", file=sys.stderr)
                        return


def main() -> None:
    print(f"Connected to {BASE_URL}. Enter a prompt, or Ctrl-C to quit.\n")
    while True:
        try:
            prompt = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not prompt:
            continue
        try:
            stream_prompt(prompt)
        except httpx.ConnectError:
            print(f"[error] Could not connect to {BASE_URL}", file=sys.stderr)
        except KeyboardInterrupt:
            print("\n[interrupted]")


if __name__ == "__main__":
    main()
