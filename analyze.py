#!/usr/bin/env python3
"""Plot load-test results produced by loadtest.py.

Reads the per-request JSONL rows and renders the two views that matter most for
an open-loop test:

  1. Latency vs. concurrency — TTFB and total latency against the number of
     in-flight requests at send time. This is the throughput/latency curve:
     it shows how the server degrades as load piles up.
  2. Latency over time — TTFB and inflight on a shared time axis, so you can
     see queueing build and drain across the run.
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd


def load(path: str) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    if df.empty:
        raise SystemExit(f"{path} has no rows")
    # Seconds since the first request launched — a readable relative time axis.
    df["t"] = df["send_epoch"] - df["send_epoch"].min()
    return df


def plot(df: pd.DataFrame, out: str) -> None:
    ok = df[df["status"] == "ok"]
    if ok.empty:
        raise SystemExit(
            "No successful requests to plot "
            f"(statuses: {df['status'].value_counts().to_dict()})"
        )

    fig, (ax_conc, ax_time) = plt.subplots(1, 2, figsize=(14, 5))

    # --- 1. latency vs concurrency -------------------------------------------
    ax_conc.scatter(ok["inflight_at_send"], ok["ttfb"], s=18, alpha=0.5, label="TTFB")
    has_total = ok["total_latency"].notna()
    if has_total.any():
        ax_conc.scatter(
            ok.loc[has_total, "inflight_at_send"],
            ok.loc[has_total, "total_latency"],
            s=18,
            alpha=0.5,
            label="total latency",
        )
    ax_conc.set_xlabel("in-flight requests at send")
    ax_conc.set_ylabel("seconds")
    ax_conc.set_title("Latency vs. concurrency")
    ax_conc.legend()
    ax_conc.grid(True, alpha=0.3)

    # --- 2. latency + concurrency over time ----------------------------------
    ax_time.scatter(
        ok["t"], ok["ttfb"], s=18, alpha=0.5, color="tab:blue", label="TTFB"
    )
    ax_time.set_xlabel("time since start (s)")
    ax_time.set_ylabel("TTFB (s)", color="tab:blue")
    ax_time.tick_params(axis="y", labelcolor="tab:blue")
    ax_time.set_title("TTFB and concurrency over time")
    ax_time.grid(True, alpha=0.3)

    ax_inflight = ax_time.twinx()
    # Sort by time so the inflight line reads left-to-right.
    s = df.sort_values("t")
    ax_inflight.plot(
        s["t"], s["inflight_at_send"], color="tab:red", alpha=0.4, label="inflight"
    )
    ax_inflight.set_ylabel("inflight at send", color="tab:red")
    ax_inflight.tick_params(axis="y", labelcolor="tab:red")

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="loadtest_results.jsonl")
    p.add_argument("-o", "--output", default="loadtest_plot.png")
    p.add_argument("--show", action="store_true", help="open an interactive window")
    args = p.parse_args()

    df = load(args.input)
    plot(df, args.output)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
