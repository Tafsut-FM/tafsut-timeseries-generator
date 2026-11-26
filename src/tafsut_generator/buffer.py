"""Read ready batches and acknowledge the active generation."""

import json
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


PROTOCOL_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def atomic_write_json(path: Path, payload: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                # Windows readers may briefly hold the destination open.
                if os.name != "nt" or attempt == 9:
                    raise
                time.sleep(0.025)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def producer_lock(root: Path):
    """Keep exactly one producer per local buffer, including after a crash."""
    with (root / ".producer.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Could not lock {root}. Use one producer per directory.") from exc
        yield
        # Closing the handle releases the OS lock. Reuse the lock file on restart.


def ready_batches(directory: str | Path) -> list[dict]:
    """List published manifests in generation order."""
    root = Path(directory)
    manifests = []
    for path in (root / "ready").glob("batch_*.json"):
        try:
            manifest = read_json(path)
            generation = manifest["generation_id"]
            expected = f"batch_{generation:06d}"
            file = root / "data" / f"{expected}.npy"
            if (path.stem != expected or manifest["path"] != file.relative_to(root).as_posix()
                    or manifest.get("status") != "ready"
                    or manifest.get("protocol_version") != PROTOCOL_VERSION):
                raise ValueError(f"Invalid ready manifest at {path}")
            if file.stat().st_size != manifest["bytes"]:
                raise ValueError(f"Array size differs from the ready manifest at {path}")
        except FileNotFoundError:
            if path.exists():
                raise
            # The producer can unpublish an older acknowledged batch mid-scan.
            continue
        manifests.append(manifest)
    return sorted(manifests, key=lambda manifest: manifest["generation_id"])


def acknowledge(directory: str | Path, generation_id: int) -> None:
    """Mark a ready batch as active after closing all older batch files."""
    root = Path(directory)
    current = root / "consumer_state.json"
    manifest_path = root / "ready" / f"batch_{generation_id:06d}.json"
    manifest = read_json(manifest_path)
    signature = manifest["config_signature_sha256"]
    if current.exists():
        previous = read_json(current)
        if (previous["config_signature_sha256"] != signature
                or generation_id < previous["active_generation_id"]):
            raise ValueError("Acknowledgements must advance within the same buffer")
    atomic_write_json(current, {
        "protocol_version": PROTOCOL_VERSION,
        "active_generation_id": generation_id,
        "active_path": str((root / manifest["path"]).resolve()),
        "config_signature_sha256": signature,
        "updated_at": utc_now(),
    })
