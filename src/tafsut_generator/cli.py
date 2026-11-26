"""Command-line entry point for the online producer."""

import argparse
import math
import multiprocessing
from pathlib import Path

from .config import Geometry, default_preset
from .producer import RunOptions, produce


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a finite, positive number of seconds")
    return seconds


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(
        description="Publish online batches of Tafsut synthetic time series.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="Read a custom mixture JSON file")
    source.add_argument("--export-preset", type=Path, help="Write the default JSON and exit")
    parser.add_argument("--output-dir", type=Path, default=Path("tafsut-buffer"),
                        help="Output buffer directory")
    parser.add_argument("--rows", type=_positive, default=256, help="Series per batch")
    parser.add_argument("--context", type=_positive, default=1024, help="Context length")
    parser.add_argument("--horizon", type=_positive, default=128, help="Forecast horizon")
    parser.add_argument("--windows", type=_positive, default=2, help="Windows per series")
    parser.add_argument("--stride", type=_positive,
                        help="Window step (horizon // 2 when omitted)")
    parser.add_argument("--seed", type=_nonnegative, default=42, help="Root RNG seed")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32",
                        help="Output array precision")
    parser.add_argument("--workers", type=_positive, default=1, help="CPU worker processes")
    parser.add_argument("--chunk-size", type=_positive, default=64, help="Rows per worker task")
    parser.add_argument("--timeout", type=_positive_seconds, default=1800,
                        help="Seconds to wait for a parallel chunk")
    parser.add_argument("--batches", type=_nonnegative, default=1,
                        help="Total generations including previous runs, or 0 for continuous mode")
    parser.add_argument("--buffer-depth", type=_positive, default=2,
                        help="Maximum ready generations (at least 2)")
    parser.add_argument("--poll-seconds", type=_positive_seconds, default=1.0,
                        help="Wait between checks while the buffer is full")

    args = parser.parse_args(argv)
    try:
        if args.export_preset:
            with args.export_preset.open("x", encoding="utf-8") as handle:
                handle.write(default_preset())
            return 0
        geometry = Geometry(args.context, args.horizon, args.windows, args.stride)
        if geometry.windows > 1 and not geometry.effective_stride:
            parser.error("provide --stride for multiple windows with a horizon of 1")
        if args.buffer_depth < 2:
            parser.error("--buffer-depth must be at least 2")
        options = RunOptions(
            geometry=geometry, rows=args.rows, dtype=args.dtype, seed=args.seed,
            workers=args.workers, chunk_size=args.chunk_size, timeout=args.timeout,
            batches=args.batches, buffer_depth=args.buffer_depth, poll_seconds=args.poll_seconds,
        )
        produce(args.output_dir, args.config, options)
    except KeyboardInterrupt:
        return 130
    except (AttributeError, ImportError, KeyError, OSError, OverflowError, RuntimeError,
            TypeError, ValueError) as exc:
        parser.exit(1, f"tafsut-generate: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
