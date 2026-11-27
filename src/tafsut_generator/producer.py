"""Produce a bounded stream of immutable batches on a local filesystem."""

import hashlib
import json
import os
import platform
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from ._runtime import _HAS_NUMBA
from .batch import write_batch
from .buffer import (
    PROTOCOL_VERSION, atomic_write_json, producer_lock, read_json, ready_batches, utc_now,
)
from .config import Geometry, load_preset


# This pair identifies the byte-equivalent modular implementation and the
# published single-file core. Recognizing the pair preserves existing buffer
# signatures. Source changes outside this pair get their own signature.
_LEGACY_CORE_SHA256 = "5c426bf09643a633bb9e2e65d09d586803bd7eec01eba38936cd85283ff24af7"
_COMPATIBLE_SOURCE_SHA256 = "fb8048b128c83d24ba4090dced3296c248e3cfb8247b2a88cf9a049fdf75c9d3"


def _generation_source_sha256() -> str:
    package = Path(__file__).resolve().parent
    paths = [
        *(package / name for name in (
            "_runtime.py", "_sampling.py", "batch.py", "config.py", "generator.py", "settings.py",
        )),
        *sorted((package / "models").glob("*.py")),
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(b"\0")
        source = path.read_text(encoding="utf-8").encode("utf-8")
        digest.update(hashlib.sha256(source).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class RunOptions:
    geometry: Geometry
    rows: int
    dtype: str
    seed: int
    workers: int
    chunk_size: int
    timeout: float
    batches: int
    buffer_depth: int
    poll_seconds: float


def _purge(root: Path, ready: list[dict], signature: str) -> int:
    ack_path = root / "consumer_state.json"
    if not ack_path.is_file():
        return len(ready)
    ack = read_json(ack_path)
    active = ack["active_generation_id"]
    if (ack.get("protocol_version") != PROTOCOL_VERSION
            or ack.get("config_signature_sha256") != signature
            or active not in {batch["generation_id"] for batch in ready}):
        # An acknowledgement is permission to delete. Require a matching ready
        # generation before applying it.
        raise ValueError(f"Invalid buffer acknowledgement in {ack_path}")

    # Unpublish before removing data so a ready manifest never points at a file
    # that this producer has deleted. Retrying also cleans up after interruption.
    for path in (root / "data").glob("batch_*.npy"):
        generation = int(path.stem.removeprefix("batch_"))
        if generation < active:
            (root / "ready" / f"{path.stem}.json").unlink(missing_ok=True)
            path.unlink()
    return sum(batch["generation_id"] >= active for batch in ready)


def produce(root: Path, preset_path: Path | None, options: RunOptions) -> None:
    preset, components = load_preset(preset_path, options.geometry)
    runtime = {
        "tafsut-generator": version("tafsut-generator"),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "system": platform.system(),
        "architecture": platform.machine(),
        "numba": version("numba") if _HAS_NUMBA else None,
    }
    source_sha256 = _generation_source_sha256()
    configuration = {
        "preset": preset,
        "geometry": asdict(options.geometry),
        "effective_stride": options.geometry.effective_stride,
        "shape": [options.rows, options.geometry.width],
        "dtype": options.dtype,
        "seed": options.seed,
        "runtime": runtime,
    }
    if source_sha256 == _COMPATIBLE_SOURCE_SHA256:
        configuration["core_sha256"] = _LEGACY_CORE_SHA256
    else:
        configuration["generator_source_sha256"] = source_sha256
    # Mapping order affects the generator's categorical choices and row allocation.
    signature = hashlib.sha256(json.dumps(configuration, allow_nan=False).encode()).hexdigest()
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with producer_lock(root):
        _produce_locked(root, components, options, configuration, signature, source_sha256)


def _produce_locked(root, components, options, configuration, signature, source_sha256):
    state_path = root / "buffer_state.json"
    state = read_json(state_path) if state_path.is_file() else {}
    if state:
        if (state.get("protocol_version") != PROTOCOL_VERSION
                or state.get("config_signature_sha256") != signature):
            raise ValueError("Buffer configuration differs. Choose a new output directory.")
    else:
        # A terminated first write can leave an unpublished state file behind.
        starting_files = {path.name for path in root.glob(".buffer_state.json.*.tmp")
                          if path.is_file()}
        others = {path.name for path in root.iterdir()} - starting_files - {".producer.lock"}
        if others:
            raise ValueError(f"Choose an empty output directory: {root}")
        for name in starting_files:
            (root / name).unlink()

    ready = ready_batches(root)
    if any(batch["config_signature_sha256"] != signature for batch in ready):
        raise ValueError("Ready batches do not match the buffer configuration")
    # If the producer stopped after publishing but before advancing state, keep
    # the published array and start at the next generation.
    next_id = max(state.get("next_generation_id", 0), 1 + max(
        (batch["generation_id"] for batch in ready), default=-1,
    ))
    state.update({
        "protocol_version": PROTOCOL_VERSION,
        "config_signature_sha256": signature,
        "resolved_experiment": configuration,
        "generator_source_sha256": source_sha256,
        "workers": options.workers,
        "chunk_size": options.chunk_size,
        "buffer_depth": options.buffer_depth,
        "created_at": state.get("created_at", utc_now()),
    })

    def update(status, **fields):
        state.update(status=status, next_generation_id=next_id, updated_at=utc_now(), **fields)
        atomic_write_json(state_path, state)

    partial = root / "data" / ".batch.partial.npy"
    update("starting", error=None)
    try:
        for name in ("data", "ready"):
            (root / name).mkdir(exist_ok=True)
        while not options.batches or next_id < options.batches:
            if (root / "STOP").exists():
                update("stopped")
                return
            if _purge(root, ready_batches(root), signature) >= options.buffer_depth:
                if state["status"] != "buffer_full":
                    update("buffer_full")
                time.sleep(options.poll_seconds)
                continue
            update("generating")
            started = time.monotonic()
            summary = write_batch(
                partial, components, generation_id=next_id, seed=options.seed,
                rows=options.rows, width=options.geometry.width, dtype=options.dtype,
                workers=options.workers, chunk_size=options.chunk_size, timeout=options.timeout,
            )
            with partial.open("r+b") as handle:
                os.fsync(handle.fileno())
            name = f"batch_{next_id:06d}"
            array_path = root / "data" / f"{name}.npy"
            partial.replace(array_path)
            atomic_write_json(root / "ready" / f"{name}.json", {
                "protocol_version": PROTOCOL_VERSION,
                "status": "ready",
                "generation_id": next_id,
                "path": array_path.relative_to(root).as_posix(),
                "storage_format": "dense-npy",
                "bytes": array_path.stat().st_size,
                "shape": configuration["shape"],
                "dtype": options.dtype,
                "produced_at": utc_now(),
                "generation_seconds": time.monotonic() - started,
                "seed": options.seed,
                "config_signature_sha256": signature,
                "component_summary": summary,
            })
            print(f"Published {array_path} ({options.rows} x {options.geometry.width}, "
                  f"{options.dtype})", flush=True)
            next_id += 1
            update("ready")
        update("complete")
    except KeyboardInterrupt:
        update("interrupted")
        raise
    except Exception as exc:
        update("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        partial.unlink(missing_ok=True)
