"""Per-row seed derivation, worker settings, and realized-sample statistics."""

from __future__ import annotations

import multiprocessing as _mp
import os
from typing import Any, Dict, Optional, Tuple

from . import _runtime as _runtime

import numpy as np

# Multiprocessing defaults: prefer forkserver/spawn over fork.  Forking a
# long-running parent after NumPy/SciPy/tqdm have been used can hang or OOM,
# especially when earlier splits are still resident in memory.  Override with
# SYNTH_MP_START_METHOD=fork|forkserver|spawn if needed.
def _select_mp_context() -> Tuple[_mp.context.BaseContext, str]:
	available = _mp.get_all_start_methods()
	requested = os.environ.get("SYNTH_MP_START_METHOD", "").strip().lower()
	if requested:
		if requested not in available:
			raise RuntimeError(
				f"SYNTH_MP_START_METHOD={requested!r} is not available; "
				f"available methods are {available}"
			)
		method = requested
	elif "forkserver" in available:
		method = "forkserver"
	elif "spawn" in available:
		method = "spawn"
	else:
		method = "fork"
	return _mp.get_context(method), method


def _mp_maxtasksperchild(default: int = 16) -> Optional[int]:
	value = os.environ.get("SYNTH_MP_MAX_TASKS_PER_CHILD")
	if value is None or value == "":
		return default
	try:
		parsed = int(value)
	except ValueError as exc:
		raise RuntimeError(
			"SYNTH_MP_MAX_TASKS_PER_CHILD must be an integer"
		) from exc
	return None if parsed <= 0 else parsed


def _mp_result_timeout() -> Optional[float]:
	value = os.environ.get("SYNTH_MP_RESULT_TIMEOUT_SEC")
	if value is None or value == "":
		return None
	try:
		parsed = float(value)
	except ValueError as exc:
		raise RuntimeError(
			"SYNTH_MP_RESULT_TIMEOUT_SEC must be a number of seconds"
		) from exc
	return None if parsed <= 0 else parsed

def _master_seed_material(seed: Optional[int]) -> Tuple[int, ...]:
	"""Resolve one call-level seed into stable entropy shared by every row."""
	ss = np.random.SeedSequence(seed)
	return tuple(int(x) for x in ss.generate_state(4, dtype=np.uint32).tolist())


def _row_rng(seed_material: Tuple[int, ...], row_index: int) -> np.random.Generator:
	"""Deterministic RNG for one global row, independent of chunks/workers."""
	ss = np.random.SeedSequence(entropy=list(seed_material), spawn_key=(int(row_index),))
	return np.random.default_rng(ss)

def _empty_realized_summary() -> Dict[str, Any]:
	return {
		"rows": 0,
		"observation_profiles": {},
		"observation_noise_families": {},
		"observation_effects": {},
		"trend_types": {},
		"probabilistic_laws": {},
		"probabilistic_subtypes": {},
		"canonical_period_bands": {},
		"canonical_reset_modes": {},
		"intermittency_modes": {},
		"ar_vol_models": {},
		"lrd_modes": {},
		"seasonal_independent_component_counts": {},
		"seasonal_period_sources": {},
		"rows_with_changepoints": 0,
		"total_changepoints": 0,
		"rows_with_impulses": 0,
		"total_impulses": 0,
	}


def _increment_counter(counter: Dict[str, int], key: Any, amount: int = 1) -> None:
	key = str(key)
	counter[key] = int(counter.get(key, 0)) + int(amount)


def _accumulate_realized(summary: Dict[str, Any], metadata: Optional[dict]) -> None:
	if metadata is None:
		return
	summary["rows"] += 1
	_increment_counter(summary["observation_profiles"], metadata.get("observation_profile", "unknown"))
	_increment_counter(
		summary["observation_noise_families"],
		metadata.get("observation_noise_family", "unknown"),
	)
	for effect in metadata.get("active_obs_effects", []) or []:
		_increment_counter(summary["observation_effects"], effect)
	_increment_counter(summary["trend_types"], metadata.get("trend_type", "none"))
	_increment_counter(
		summary["probabilistic_laws"], metadata.get("probabilistic_law", "unspecified")
	)
	_increment_counter(
		summary["probabilistic_subtypes"], metadata.get("probabilistic_subtype", "default")
	)
	canonical = metadata.get("canonical_process") or {}
	if canonical.get("period_band") is not None:
		_increment_counter(summary["canonical_period_bands"], canonical["period_band"])
	if canonical.get("type") == "cumulative_counter":
		_increment_counter(summary["canonical_reset_modes"],
			"reset" if canonical.get("reset") else "monotone")
	_increment_counter(
		summary["intermittency_modes"], metadata.get("intermittency_mode", "none")
	)
	_increment_counter(summary["ar_vol_models"], metadata.get("ar_vol_model", "none"))
	_increment_counter(summary["lrd_modes"], metadata.get("lrd_mode", "none"))
	seas = metadata.get("seasonality", {}) or {}
	_increment_counter(
		summary["seasonal_independent_component_counts"],
		seas.get("independent_component_count", 0),
	)
	for source in seas.get("period_sources", []) or []:
		_increment_counter(summary["seasonal_period_sources"], source)
	n_cp = int(metadata.get("n_changepoints", 0) or 0)
	n_imp = int(metadata.get("n_impulse_events", 0) or 0)
	summary["total_changepoints"] += n_cp
	summary["total_impulses"] += n_imp
	summary["rows_with_changepoints"] += int(n_cp > 0)
	summary["rows_with_impulses"] += int(n_imp > 0)


def _merge_realized(target: Dict[str, Any], source: Dict[str, Any]) -> None:
	for key in ("rows", "rows_with_changepoints", "total_changepoints",
				"rows_with_impulses", "total_impulses"):
		target[key] += int(source.get(key, 0))
	for key in (
			"observation_profiles", "observation_noise_families",
			"observation_effects", "trend_types", "probabilistic_laws",
			"probabilistic_subtypes", "canonical_period_bands", "canonical_reset_modes",
			"intermittency_modes", "ar_vol_models", "lrd_modes",
			"seasonal_independent_component_counts", "seasonal_period_sources",
	):
		for name, count in (source.get(key, {}) or {}).items():
			_increment_counter(target[key], name, int(count))
