"""Numerical thread defaults and optional acceleration and progress support."""

import os

# Keep BLAS/OpenMP libraries from oversubscribing or deadlocking inside
# multiprocessing workers. These must be set before importing NumPy/SciPy.
for _thread_var in (
		"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
		"VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
	os.environ.setdefault(_thread_var, "1")

try:
	from numba import njit as _njit

	_HAS_NUMBA = True
except ImportError:
	_HAS_NUMBA = False


	def _njit(*args, **kwargs):  # no-op fallback
		def _wrap(fn):
			return fn

		if args and callable(args[0]):
			return args[0]
		return _wrap

# ── Progress bar (optional) ──
try:
	from tqdm.auto import tqdm as _tqdm
	_HAS_TQDM = True
except ImportError:
	_HAS_TQDM = False

	class _NullBar:
		def update(self, n=1): pass
		def close(self): pass
		def __enter__(self): return self
		def __exit__(self, *a): pass
		def set_description(self, *a, **k): pass

	def _fallback_progress_iter(iterable, total=None, desc=None):
		for n, x in enumerate(iterable, start=1):
			yield x
			if total and n % max(1, total // 20) == 0:
				print(f"  {desc or 'progress'}: {n}/{total} ({100*n/total:.0f}%)", flush=True)

	def _tqdm(iterable=None, total=None, desc=None, disable=False, **kwargs):
		"""Small tqdm-compatible fallback without generator-function return bugs."""
		if iterable is None:
			return _NullBar()
		if disable:
			return iterable
		return _fallback_progress_iter(iterable, total=total, desc=desc)
