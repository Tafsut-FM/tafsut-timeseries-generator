"""Allocate mixture rows and stream them into a shuffled NumPy array."""

import multiprocessing as mp
from collections.abc import Iterable, Iterator
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

from ._sampling import _row_rng
from .config import Component
from .generator import _worker_generate_chunk

import numpy as np


def _allocate_rows(total: int, components: list[Component]) -> tuple[list[int], list[float]]:
    weights = [Fraction(str(component.weight)) for component in components]
    mass = sum(weights)
    shares = [weight / mass for weight in weights]
    quotas = [total * share for share in shares]
    counts = [int(quota) for quota in quotas]
    order = sorted(range(len(counts)), key=lambda i: quotas[i] - counts[i], reverse=True)
    # Stable ties follow preset order. Each batch has exactly the requested row count.
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts, [float(share) for share in shares]


def _generate_chunk(task: tuple) -> tuple[int, int, np.ndarray, int]:
    index, start, end, component, seed = task
    if component.sampler is None:
        _, values, _, stats = _worker_generate_chunk(
            (component.config, start, end, seed, False, True, np.float64)
        )
        return index, start, values, stats["n_rejected"]

    width = component.config.total_length
    values = np.empty((end - start, width), dtype=np.float64)
    for row in range(start, end):
        series = np.asarray(component.sampler(component.config, _row_rng(seed, row)))
        if series.shape != (width,) or series.dtype.kind not in "buif":
            raise ValueError(f"{component.name}: sampler must return {width} real values per row")
        if not np.isfinite(series).any():
            raise ValueError(f"{component.name}: sampler returned a row without any observations")
        values[row - start] = series
    return index, start, values, 0


def _chunks(tasks: Iterable[tuple], workers: int, timeout: float) -> Iterator[tuple]:
    if workers == 1:
        yield from map(_generate_chunk, tasks)
        return
    # Spawn also works on Windows and does not inherit other threads from the producer.
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.imap_unordered(_generate_chunk, tasks)
        while True:
            try:
                result = results.next(timeout=timeout)
            except StopIteration:
                return
            except mp.TimeoutError as exc:
                raise TimeoutError(f"No generation chunk completed in {timeout:g} seconds") from exc
            yield result


def write_batch(
    path: Path, components: list[Component], *, generation_id: int, seed: int,
    rows: int, width: int, dtype: str, workers: int, chunk_size: int, timeout: float,
) -> list[dict]:
    counts, weights = _allocate_rows(rows, components)
    offsets = list(accumulate(counts, initial=0))
    shuffle_seed = np.random.SeedSequence(seed, spawn_key=(generation_id, 0))
    # Each row's RNG is indexed within its component. The independent shuffle maps
    # every source index to its final position regardless of worker completion order.
    destinations = np.random.default_rng(shuffle_seed).permutation(rows)
    seeds = [
        tuple(int(value) for value in sequence.generate_state(4))
        for sequence in (
            np.random.SeedSequence(seed, spawn_key=(generation_id, 1, i))
            for i in range(len(components))
        )
    ]
    tasks = (
        (i, start, min(start + chunk_size, count), component, seeds[i])
        for i, (component, count) in enumerate(zip(components, counts))
        for start in range(0, count, chunk_size)
    )
    worker_count = min(workers, sum((n + chunk_size - 1) // chunk_size for n in counts))
    rejected = [0] * len(components)
    dtype_limit = np.finfo(dtype).max
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(rows, width))
    results = _chunks(tasks, worker_count, timeout)
    try:
        for index, start, values, n_rejected in results:
            if np.any(np.abs(values) > dtype_limit):
                raise ValueError(f"{components[index].name}: infinite or out-of-range observation")
            # The core uses NaN for missing values. The report's storage format uses +inf.
            values[np.isnan(values)] = np.inf
            first = offsets[index] + start
            array[destinations[first:first + len(values)]] = values
            rejected[index] += n_rejected
        array.flush()
    finally:
        try:
            results.close()
        finally:
            del array  # Release the file mapping before publishing the array on Windows.

    return [
        {"name": component.name, "weight": weight, "rows": count,
         "seed_material": material, "rejections": failures}
        for component, weight, count, material, failures
        in zip(components, weights, counts, seeds, rejected)
    ]
