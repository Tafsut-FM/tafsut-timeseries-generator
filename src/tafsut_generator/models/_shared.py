"""Signal properties, context calibration, and shared stochastic primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from ..settings import GeneratorConfig

@dataclass
class SignalProperties:
	"""
    Semantic flags describing what kind of signal the observation layer
    is about to corrupt.  Set by the pipeline after intermittency, warp,
    and scale/offset.  The observation layer consults these to skip or
    adapt incompatible effects.

    Rules enforced:
      non_negative + integer_valued → "count data"
        - additive noise → add then clamp to 0; or use Poisson-like noise
        - skip: polarity errors, negative spikes, negative permanent shifts
        - skip: gain drift, lossy smoothing, soft clipping (destroy integers)
        - after all effects: round to nearest integer
      non_negative only → "durations / positive continuous"
        - additive noise → add then clamp to 0
        - skip: polarity errors, negative permanent shifts
      bounded → "[lo, hi] data"
        - noise std scaled down to stay in bounds (mostly)
        - after all effects: clamp to [lo, hi]
        - skip: wrap-around, large spikes, permanent shift
      sparse → "mostly-zero with events"
        - skip: lossy smoothing, aggregation (mean), forward-fill dropout
        - baseline wander amplitude capped
      high_dynamic_range → "exponential growth / huge scale variation"
        - quantization forced to log mode
        - skip: hard percentile clipping (would destroy tails)
    """
	non_negative: bool = False
	integer_valued: bool = False
	bounded: bool = False
	bound_lo: float = 0.0
	bound_hi: float = 1.0
	sparse: bool = False
	high_dynamic_range: bool = False

_WC_CACHE: Dict[tuple, Tuple[list, np.ndarray]] = {}


def _calibration_view(signal: np.ndarray, config: GeneratorConfig) -> np.ndarray:
	"""Return the only samples allowed to calibrate a row transformation."""
	x = np.asarray(signal)
	if str(getattr(config, "calibration_reference", "context")) == "full_series":
		return x
	C = int(np.clip(int(getattr(config, "C", len(x))), 1, len(x)))
	return x[:C]


def _finite_calibration_view(signal: np.ndarray, config: GeneratorConfig) -> np.ndarray:
	ref = _calibration_view(signal, config)
	return ref[np.isfinite(ref)]


def _calibration_standardize(signal: np.ndarray, config: GeneratorConfig) -> np.ndarray:
	"""Standardize a complete row using context-visible location and scale only."""
	ref = _finite_calibration_view(signal, config)
	location = float(np.mean(ref)) if ref.size else 0.0
	scale = (float(np.std(ref)) if ref.size else 0.0) + 1e-12
	return (np.asarray(signal, dtype=float) - location) / scale


def _causal_bounded_state(
		T: int, rng: np.random.Generator, evolution_rate: float,
) -> np.ndarray:
	"""Stationary forward state in (-1, 1) with prefix-stable RNG consumption."""
	if T <= 0:
		return np.empty(0, dtype=float)
	rate = float(np.clip(evolution_rate, 1e-5, 0.25))
	rho = float(np.exp(-10.0 * rate))
	innovation_scale = float(np.sqrt(max(1.0 - rho * rho, 1e-8)))
	state = np.empty(T, dtype=float)
	state[0] = rng.normal()
	if T > 1:
		innovations = rng.normal(size=T - 1)
		for t in range(1, T):
			state[t] = rho * state[t - 1] + innovation_scale * innovations[t - 1]
	return np.tanh(state)



def _weighted_choice(weights: Dict[str, float], rng: np.random.Generator) -> str:
	# The RNG draws an index, so cache entries must preserve key order.
	# Otherwise the first component to use these weights can change later draws.
	cache_key = tuple(weights.items())
	cached = _WC_CACHE.get(cache_key)
	if cached is not None:
		keys, probs = cached
	else:
		keys = list(weights.keys())
		probs = np.array([max(0.0, weights[k]) for k in keys], dtype=np.float64)
		s = probs.sum()
		if s <= 0:
			probs[:] = 1.0 / len(keys)
		else:
			probs /= s
		_WC_CACHE[cache_key] = (keys, probs)
	return keys[rng.choice(len(keys), p=probs)]


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
	"""Numerically stable sigmoid for schedule and intermittency gates."""
	x = np.clip(x, -60.0, 60.0)
	return 1.0 / (1.0 + np.exp(-x))


def _sample_periodic_gate(
		T: int,
		rng: np.random.Generator,
		duty_mode_weights: Dict[str, float],
		duty_ranges: Dict[str, Tuple[float, float]],
		edge_softness_range: Tuple[float, float],
		*,
		effect: Optional[np.ndarray] = None,
		period_range: Optional[Tuple[int, int]] = None,
		requested_duty: Optional[float] = None,
		context_length: Optional[int] = None,
		period_mode: str = "absolute_steps",
		visible_cycle_mode_weights: Optional[Dict[str, float]] = None,
		visible_cycle_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
		visible_cycle_sampling: str = "log_uniform",
		min_period: int = 8,
		max_period_frac_of_context: float = 0.95,
		period_sampling: str = "uniform",
) -> Tuple[np.ndarray, dict]:
	"""Sample a duty-cycle gate for schedule or intermittency use.

	When ``effect`` is provided, the gate thresholds that rendered field at the
	selected duty-cycle quantile. Without an effect, a periodic phase box is
	sampled directly and softened with a sigmoid around its active interval.

	For intermittency, prefer ``period_mode='context_visible_cycles'``: sample
	the number of visible cycles inside the model context C, then set
	``period = round(C / visible_cycles)``. This makes the gate prior invariant
	to context-length changes and intentionally covers few-repeat long cycles.
	"""
	duty_mode = _weighted_choice(duty_mode_weights, rng)
	lo, hi = duty_ranges.get(duty_mode, (0.10, 0.90))
	lo = float(np.clip(lo, 1e-4, 0.9999))
	hi = float(np.clip(max(hi, lo), lo, 0.9999))
	q = float(np.clip(requested_duty if requested_duty is not None else rng.uniform(lo, hi), lo, hi))
	es_lo, es_hi = edge_softness_range
	es_lo = max(float(es_lo), 1e-3)
	es_hi = max(float(es_hi), es_lo * (1.0 + 1e-6))
	edge_softness = float(np.exp(rng.uniform(np.log(es_lo), np.log(es_hi))))

	if effect is not None:
		e = np.asarray(effect, dtype=float)
		e_std = float(np.std(e))
		if e_std <= 1e-12:
			raise ValueError(
				"_sample_periodic_gate(effect=...) requires a non-constant effect; "
				"refusing to silently replace it with an all-one gate."
			)
		e_norm = (e - float(np.mean(e))) / (e_std + 1e-12)
		threshold = float(np.quantile(e_norm, 1.0 - q))
		gate = _stable_sigmoid(edge_softness * (e_norm - threshold))
		meta = {
			"periodic": True,
			"source": "effect_quantile",
			"duty_cycle_requested": q,
			"duty_cycle_realized": float(np.mean(gate > 0.5)),
			"gate_mean": float(np.mean(gate)),
			"duty_mode": str(duty_mode),
			"edge_softness": edge_softness,
			"threshold": threshold,
		}
		return gate, meta

	period_source = "phase_box_absolute_steps"
	visible_cycles = None
	visibility_mode = None
	context_len = int(context_length if context_length is not None else T)
	context_len = max(context_len, 2)

	if period_mode == "context_visible_cycles":
		vc_ranges = visible_cycle_ranges or {
			"few_repeat": (1.5, 3.0),
			"normal": (3.0, 24.0),
			"fast": (24.0, 128.0),
		}
		vc_weights = visible_cycle_mode_weights or {k: 1.0 for k in vc_ranges}
		visibility_mode = str(_weighted_choice(vc_weights, rng))
		vc_lo, vc_hi = vc_ranges.get(visibility_mode, (3.0, 24.0))
		vc_lo = max(float(vc_lo), 1e-6)
		vc_hi = max(float(vc_hi), vc_lo * (1.0 + 1e-6))
		if visible_cycle_sampling == "uniform":
			visible_cycles = float(rng.uniform(vc_lo, vc_hi))
		else:
			visible_cycles = float(np.exp(rng.uniform(np.log(vc_lo), np.log(vc_hi))))
		min_p = max(2, int(min_period))
		max_p = max(min_p, int(round(float(max_period_frac_of_context) * context_len)))
		period_int = int(round(context_len / max(visible_cycles, 1e-6)))
		period_int = int(np.clip(period_int, min_p, max_p))
		period = float(period_int)
		# Recompute after clipping so metadata reflects what the model context sees.
		visible_cycles = float(context_len / max(period, 1.0))
		period_source = "context_visible_cycles"
	else:
		lo_p, hi_p = period_range if period_range is not None else (8, max(8, min(T, 512)))
		lo_p = max(2, int(lo_p))
		hi_p = max(lo_p, int(min(max(hi_p, lo_p), max(T, lo_p))))
		if period_sampling == "log_uniform":
			period = float(int(np.clip(
				round(np.exp(rng.uniform(np.log(lo_p), np.log(hi_p)))),
				lo_p, hi_p,
			)))
		else:
			period = float(_inclusive_int(rng, (lo_p, hi_p)))
		visible_cycles = float(context_len / max(period, 1.0))

	phase_center = float(rng.random())
	phase = (np.arange(T, dtype=float) / max(period, 1.0)) % 1.0
	distance = np.abs((phase - phase_center + 0.5) % 1.0 - 0.5)
	gate = _stable_sigmoid(edge_softness * (0.5 * q - distance))
	meta = {
		"periodic": True,
		"source": "phase_box",
		"period_source": period_source,
		"period": period,
		"context_length": int(context_len),
		"context_visible_cycles": float(visible_cycles),
		"visibility_mode": visibility_mode,
		"phase_center": phase_center,
		"duty_cycle_requested": q,
		"duty_cycle_realized": float(np.mean(gate > 0.5)),
		"gate_mean": float(np.mean(gate)),
		"duty_mode": str(duty_mode),
		"edge_softness": edge_softness,
	}
	return gate, meta

def _inclusive_int(rng: np.random.Generator, lohi: Tuple[int, int]) -> int:
	"""Draw an integer from the INCLUSIVE range [lo, hi].

    Replaces the widespread `_inclusive_int(rng, some_n_range)` idiom which is
    upper-exclusive and therefore subtly wrong almost everywhere it's used.
    """
	lo, hi = int(lohi[0]), int(lohi[1])
	if hi < lo:
		raise ValueError(f"inclusive range requires hi >= lo, got ({lo}, {hi})")
	return int(rng.integers(lo, hi + 1))

class _StructuralGenerationReject(RuntimeError):
	"""Internal retry signal for semantic failures before observation noise."""
	def __init__(self, reason: str):
		super().__init__(reason)
		self.reason = str(reason)
