"""
Synthetic Time Series Generator — Foundation Model Training
==============================================================================

Built on composed across
13 pipeline stages to produce arbitrarily rich, diverse synthetic time series
covering the full landscape of real-world univariate signals.

Pipeline order (per series):
    1.  Seasonality          (multi-scale periodic + latent clock recurrence)
    2.  FM warp              (time-axis warping)
    3.  LatentCalendarLayer  (latent bases + periodic/soft/cycle-snapped gating, post-FM)
    4.  LaggedDriverModule   (latent driver + delayed structured copies)
    5.  AM envelope          (multiplicative)
    6.  Trend                (atomic, Markov steps, PWL, RW, logistic, exp, OU, ...)
    7.  Impulse Response     (event kernels: sharp onset + slow decay)
    8.  Changepoint/Regime   (structural breaks with type taxonomy)
    9.  AR/GARCH Residuals   (ARMA + GARCH/GJR-GARCH volatility)
    10. Long-Range Dep.      (fGn / ARFIMA in level and/or volatility)
    11. Intermittency Layer  (sparse, counts, HMM, ZIP, ZINB, Hawkes, Croston, ...)
    12. Scale/Offset         (random affine with relative offset)
    13. Observation Layer    (23 composable sensor/measurement effects)

Output: np.ndarray of shape (N_series, T)
"""

from __future__ import annotations
from enum import Enum
from dataclasses import dataclass, field
from copy import copy
from typing import Optional, List, Tuple, Dict, Union, Any

import os

# Keep BLAS/OpenMP libraries from oversubscribing or deadlocking inside
# multiprocessing workers. These must be set before importing NumPy/SciPy.
for _thread_var in (
		"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
		"VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
	os.environ.setdefault(_thread_var, "1")

import re
import multiprocessing as _mp
import numpy as np
from scipy.signal import lfilter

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


# ── Fast PCHIP interpolation (avoids heavy scipy.interpolate overhead) ──

def _fast_pchip_interpolate(
		x: np.ndarray, y: np.ndarray, x_new: np.ndarray,
) -> np.ndarray:
	"""Monotone pchip interpolation without scipy object overhead.

    Implements the Fritsch–Carlson derivative computation and Hermite
    cubic evaluation entirely in NumPy, avoiding the ~0.5 ms per-call
    overhead of ``scipy.interpolate.PchipInterpolator``.
    """
	n = len(x)
	if n < 2:
		return np.full(len(x_new), y[0], dtype=float)
	if n == 2:
		return np.interp(x_new, x, y)

	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=float)

	h = np.diff(x)
	delta = np.diff(y) / h

	# ── Derivatives (Fritsch–Carlson) ──
	d = np.zeros(n)
	# Interior points — vectorised
	prod = delta[:-1] * delta[1:]
	pos = prod > 0
	idx = np.where(pos)[0] + 1  # interior indices where d != 0
	w1 = 2.0 * h[idx] + h[idx - 1]
	w2 = h[idx] + 2.0 * h[idx - 1]
	d[idx] = (w1 + w2) / (w1 / delta[idx - 1] + w2 / delta[idx])

	# End-points (one-sided, shape-preserving)
	def _end_deriv(h0, h1, d0, d1):
		dd = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
		if dd * d0 < 0:
			dd = 0.0
		elif d0 * d1 < 0 and abs(dd) > abs(3.0 * d0):
			dd = 3.0 * d0
		return dd

	d[0] = _end_deriv(h[0], h[1], delta[0], delta[1])
	d[-1] = _end_deriv(h[-1], h[-2], delta[-1], delta[-2])

	# ── Evaluate ──
	idx = np.searchsorted(x, x_new) - 1
	idx = np.clip(idx, 0, n - 2)

	t = (x_new - x[idx]) / h[idx]
	t2 = t * t
	t3 = t2 * t

	h00 = 2.0 * t3 - 3.0 * t2 + 1.0
	h10 = t3 - 2.0 * t2 + t
	h01 = -2.0 * t3 + 3.0 * t2
	h11 = t3 - t2

	return (h00 * y[idx]
			+ h10 * h[idx] * d[idx]
			+ h01 * y[idx + 1]
			+ h11 * h[idx] * d[idx + 1])


# ============================================================
# 0. SIGNAL PROPERTIES  (Propagated through pipeline)
# ============================================================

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


# ============================================================
# 1. ATOMIC SHAPE GENERATOR  (The Single Primitive)
# ============================================================

def generate_atomic_shape(
		T: int = 100,
		K: int = 5,
		B: float = 10.0,
		L: float = 1.0,
		bridge: bool = True,
		method: str = "linear",
		start_val: float = None,
		end_val: float = None,
		rng: np.random.Generator = None,
		seed: int = None,
		segment_method_weights: Optional[Dict[str, float]] = None,
		jump_prob: float = 0.0,
		jump_scale_range: Tuple[float, float] = (0.5, 2.5),
		jump_bypass_L: bool = True,
) -> np.ndarray:
	"""
    Generate an atomic shape of length T.

    Parameters
    ----------
    T       : int   – number of time steps
    K       : int   – number of anchor points (>=3 if bridge, else >=2)
    B       : float – global amplitude bound  (values in [-B, B])
    L       : float – anchor-to-anchor slope bound. For ``linear`` and
              ``pchip`` this gives a Lipschitz-like per-step bound between
              anchors. ``piecewise_constant`` holds anchors flat and may jump
              at anchor boundaries; it preserves the sampled anchor variation
              constraints but intentionally allows discontinuities.
    bridge  : bool  – if True, last value equals first (seamless tiling)
    method  : str   – 'linear', 'pchip', 'piecewise_constant', or 'mixed'.
              In 'mixed' mode every anchor interval samples its own rendering
              method from segment_method_weights, enabling smooth and flat
              pieces inside the same primitive.
    jump_prob : float – per-anchor probability of an explicit level shift.
              When jump_bypass_L=True, these jumps bypass the Lipschitz
              envelope but remain clipped to [-B, B].  This is intended for
              square-like edges, saw resets, and abrupt repeated motifs.
    start_val, end_val : optional fixed endpoints
    rng     : numpy Generator (preferred over seed)
    seed    : int   – fallback seed if rng is None
    """
	if rng is None:
		rng = np.random.default_rng(seed)

	K = min(max(K, 3 if bridge else 2), T)

	if T <= 2:
		K = min(K, T)
		if T == 1:
			val = start_val if start_val is not None else rng.uniform(-B, B)
			return np.array([np.clip(val, -B, B)])

	n_inner = max(K - 2, 0)
	if n_inner > 0 and T > 2:
		inner_t = rng.choice(T - 2, size=min(n_inner, T - 2), replace=False) + 1
	else:
		inner_t = np.array([], dtype=int)
	t_anchors = np.sort(np.concatenate(([0], inner_t, [T - 1])))
	K = len(t_anchors)
	v_anchors = np.zeros(K)
	negB = -B
	actual_jumps = 0

	if start_val is not None:
		v_anchors[0] = np.clip(start_val, negB, B)
	else:
		v_anchors[0] = rng.uniform(negB, B)

	has_fixed_end = False
	if bridge:
		v_anchors[-1] = v_anchors[0]
		loop_end = K - 1
		has_fixed_end = True
	elif end_val is not None:
		v_anchors[-1] = np.clip(end_val, -B, B)
		loop_end = K - 1
		has_fixed_end = True
	else:
		loop_end = K

	if has_fixed_end:
		max_possible = L * (T - 1)
		if abs(v_anchors[-1] - v_anchors[0]) > max_possible:
			direction = np.sign(v_anchors[-1] - v_anchors[0])
			v_anchors[-1] = v_anchors[0] + direction * max_possible
			v_anchors[-1] = np.clip(v_anchors[-1], -B, B)

	jump_prob = float(np.clip(jump_prob, 0.0, 1.0))
	j_lo, j_hi = jump_scale_range
	j_lo = max(float(j_lo), 0.0)
	j_hi = max(float(j_hi), j_lo)

	for i in range(1, loop_end):
		t_curr, t_prev = t_anchors[i], t_anchors[i - 1]
		dt_fwd = t_curr - t_prev

		# Explicit level-shift branch.  The jump is sampled relative to the
		# previous anchor and then clipped to the global amplitude range.  This
		# bypasses the Lipschitz bound only when requested.
		if jump_prob > 0.0 and jump_bypass_L and rng.random() < jump_prob:
			jump_mag = rng.uniform(j_lo, j_hi) * max(float(B), 1e-12)
			sign = -1.0 if rng.random() < 0.5 else 1.0
			v_anchors[i] = np.clip(v_anchors[i - 1] + sign * jump_mag, -B, B)
			actual_jumps += 1
			continue

		lo = v_anchors[i - 1] - L * dt_fwd
		hi = v_anchors[i - 1] + L * dt_fwd

		if has_fixed_end:
			dt_bwd = t_anchors[-1] - t_curr
			lo_bwd = v_anchors[-1] - L * dt_bwd
			hi_bwd = v_anchors[-1] + L * dt_bwd
			lo = max(-B, lo, lo_bwd)
			hi = min(B, hi, hi_bwd)
		else:
			lo = max(-B, lo)
			hi = min(B, hi)

		lo = min(lo, hi)
		# Non-bypass jumps keep the Lipschitz envelope but bias toward the edge
		# of the feasible interval to create sharper ramps without discontinuity.
		if jump_prob > 0.0 and (not jump_bypass_L) and rng.random() < jump_prob:
			v_anchors[i] = lo if rng.random() < 0.5 else hi
			actual_jumps += 1
		else:
			v_anchors[i] = rng.uniform(lo, hi)

	t_full = np.arange(T)
	if method == "linear":
		return np.interp(t_full, t_anchors, v_anchors)
	elif method == "pchip":
		return _fast_pchip_interpolate(t_anchors, v_anchors, t_full)
	elif method == "piecewise_constant":
		out = np.empty(T, dtype=float)
		for i in range(1, K):
			out[t_anchors[i - 1]:t_anchors[i]] = v_anchors[i - 1]
		out[t_anchors[-1]:] = v_anchors[-1]
		return out
	elif method == "mixed":
		weights = segment_method_weights or {
			"linear": 0.25,
			"pchip": 0.35,
			"piecewise_constant": 0.40,
		}
		allowed = {"linear", "pchip", "piecewise_constant"}
		weights = {str(k): float(v) for k, v in weights.items()
				   if str(k) in allowed and float(v) > 0.0}
		if not weights:
			weights = {"linear": 1.0}
		linear_full = np.interp(t_full, t_anchors, v_anchors)
		pchip_full = _fast_pchip_interpolate(t_anchors, v_anchors, t_full)
		out = np.empty(T, dtype=float)
		for i in range(1, K):
			seg_start = int(t_anchors[i - 1])
			seg_end = int(t_anchors[i])
			seg_end_write = seg_end if i < K - 1 else seg_end + 1
			seg_method = _weighted_choice(weights, rng)
			if seg_method == "piecewise_constant":
				out[seg_start:seg_end_write] = v_anchors[i - 1]
			elif seg_method == "pchip":
				out[seg_start:seg_end_write] = pchip_full[seg_start:seg_end_write]
			else:
				out[seg_start:seg_end_write] = linear_full[seg_start:seg_end_write]
		return out
	else:
		raise ValueError(
			"method must be 'linear', 'pchip', 'piecewise_constant', or 'mixed'"
		)


def _auto_K(P: int) -> int:
	"""Scale number of anchors with period length."""
	return int(np.clip(round(3 + 1.5 * np.log2(max(P, 2))), 4, 24))


def _auto_L(L_base: float, P: int, P_ref: int = 24) -> float:
	"""Scale Lipschitz constant inversely with period length."""
	return L_base * (P_ref / max(P, 2)) ** 0.5


# ── Loop-accelerated helpers ──
# Tight Python loops that dominate profiling; extracted so that an
# optional Numba @njit can be dropped in without touching the call
# sites.  Even without Numba the isolated helper is faster than the
# in-method version because it avoids repeated attribute lookups.

@_njit(cache=True)
def _garch_loop(
		z: np.ndarray, omega: float, alpha: float, beta: float,
		gamma: float, unconditional_var: float, gjr: bool,
) -> np.ndarray:
	T = len(z)
	sigma2 = np.empty(T)
	eps = np.empty(T)
	sigma2[0] = unconditional_var
	eps[0] = z[0] * np.sqrt(unconditional_var)
	if gjr:
		for t in range(1, T):
			e_prev = eps[t - 1]
			e2 = e_prev * e_prev
			lev = gamma * e2 * (e_prev < 0)
			s2 = omega + alpha * e2 + beta * sigma2[t - 1] + lev
			if s2 < 1e-12:
				s2 = 1e-12
			sigma2[t] = s2
			eps[t] = z[t] * np.sqrt(s2)
	else:
		for t in range(1, T):
			e2 = eps[t - 1] * eps[t - 1]
			s2 = omega + alpha * e2 + beta * sigma2[t - 1]
			if s2 < 1e-12:
				s2 = 1e-12
			sigma2[t] = s2
			eps[t] = z[t] * np.sqrt(s2)
	return eps


def _ou_process(
		mu: np.ndarray, theta: float, sigma: float,
		noise: np.ndarray,
) -> np.ndarray:
	"""Ornstein–Uhlenbeck via lfilter (replaces per-step Python loop)."""
	T = len(mu)
	phi = 1.0 - theta
	forcing = np.empty(T)
	forcing[0] = mu[0] + noise[0]
	forcing[1:] = theta * mu[1:] + noise[1:]
	return lfilter(np.array([1.0]), np.array([1.0, -phi]), forcing)


def _damped_linear_process(
		target: np.ndarray, phi: float, noise: np.ndarray,
) -> np.ndarray:
	"""Damped linear trend via lfilter."""
	T = len(target)
	forcing = np.empty(T)
	forcing[0] = target[0]
	forcing[1:] = (1.0 - phi) * target[1:] + noise[1:]
	return lfilter(np.array([1.0]), np.array([1.0, -phi]), forcing)


def _colored_ar1(rho: float, white: np.ndarray) -> np.ndarray:
	"""Coloured AR(1) noise via lfilter."""
	T = len(white)
	scale = np.sqrt(1.0 - rho * rho)
	inp = np.empty(T)
	inp[0] = white[0]
	inp[1:] = scale * white[1:]
	return lfilter(np.array([1.0]), np.array([1.0, -rho]), inp)


def _arfima_coeffs(d: float, n_coeff: int) -> np.ndarray:
	"""ARFIMA(0,d,0) fractional-integration coefficients for (1-B)^(-d)."""
	pi_coeffs = np.empty(n_coeff)
	pi_coeffs[0] = 1.0
	if n_coeff <= 1:
		return pi_coeffs
	k = np.arange(1, n_coeff, dtype=float)
	# psi_k = psi_{k-1} * (k - 1 + d) / k. Positive d therefore
	# produces persistent positive low-lag dependence; negative d is antipersistent.
	ratios = (k - 1.0 + float(d)) / k
	np.cumprod(ratios, out=pi_coeffs[1:])
	return pi_coeffs


def _sar_vectorised(residuals: np.ndarray, P: int, coeff: float) -> np.ndarray:
	"""Seasonal AR addition without a Python loop."""
	sar = np.zeros_like(residuals)
	sar[P:] = coeff * residuals[:-P]
	return residuals + sar


# ============================================================
# 3. ENUMERATIONS
# ============================================================

class IntermittencyMode(str, Enum):
	NONE = "none"
	SPARSE_CONTINUOUS = "sparse_continuous"
	DISCRETE_COUNTS = "discrete_counts"
	HMM_MULTISTATE = "hmm_multistate"
	ZIP = "zip"
	ZINB = "zinb"
	HAWKES_CONTINUOUS = "hawkes_continuous"
	CROSTON = "croston"
	SELF_CORRECTING = "self_correcting"


class NoiseFamilyType(str, Enum):
	GAUSSIAN = "gaussian"
	STUDENT_T = "student_t"
	LAPLACE = "laplace"
	HETEROSCEDASTIC_GAUSSIAN = "heteroscedastic_gaussian"
	CAUCHY_MIXTURE = "cauchy_mixture"
	COLORED_AR1 = "colored_ar1"
	SKEW_NORMAL = "skew_normal"


# ============================================================
# 4. CONFIGURATION
# ============================================================

def _default_trend_weights() -> Dict[str, float]:
	return {
		"atomic_shape": 0.20, "random_walk": 0.18, "linear": 0.10,
		"piecewise_linear": 0.12, "step_function": 0.08, "logistic": 0.08,
		"exponential": 0.06, "mean_reverting": 0.10, "damped_linear": 0.08,
	}


def _default_noise_weights() -> Dict[str, float]:
	# Structure-focused curriculum keeps additive Gaussian noise only.
	return {
		"gaussian": 1.0, "student_t": 0.0, "laplace": 0.0,
		"heteroscedastic_gaussian": 0.0, "cauchy_mixture": 0.0,
		"colored_ar1": 0.0, "skew_normal": 0.0,
	}


def _default_observation_profile_weights() -> Dict[str, float]:
	"""Row-level observation regimes, sampled independently of structure."""
	return {"clean": 0.70, "noisy": 0.25, "artifact": 0.05}


def _default_observation_profiles() -> Dict[str, Dict[str, Any]]:
	"""Auditable measurement regimes, independent of the structural law.

	Clean still contains ordinary measurement noise, noisy represents real
	heteroscedastic/correlated measurement processes, and artifact is the
	deliberately small robustness tail for failures that are not explained by
	the latent forecasting law.
	"""
	all_noise = {
		"gaussian": 0.48, "student_t": 0.12, "laplace": 0.06,
		"heteroscedastic_gaussian": 0.16, "cauchy_mixture": 0.0,
		"colored_ar1": 0.13, "skew_normal": 0.05,
	}
	clean = {
		"obs_noise_family": "random",
		"obs_noise_family_weights": {
			"gaussian": 0.82, "student_t": 0.04, "laplace": 0.03,
			"heteroscedastic_gaussian": 0.06, "cauchy_mixture": 0.0,
			"colored_ar1": 0.04, "skew_normal": 0.01,
		},
		"obs_noise_snr_range": (80.0, 220.0),
	}
	for name in (
		"bias_drift", "gain_drift", "baseline_wander", "spike", "clipping",
		"quantization", "censoring", "stuck", "duplicate", "jitter", "rounding",
	):
		clean[f"obs_{name}_prob"] = 0.0
	noisy = {
		"obs_noise_family": "random",
		"obs_noise_family_weights": {
			"gaussian": 0.40, "student_t": 0.12, "laplace": 0.07,
			"heteroscedastic_gaussian": 0.23, "cauchy_mixture": 0.0,
			"colored_ar1": 0.14, "skew_normal": 0.04,
		},
		"obs_noise_snr_range": (22.0, 100.0),
		"obs_bias_drift_enabled": True, "obs_bias_drift_prob": 0.08,
		"obs_gain_drift_enabled": True, "obs_gain_drift_prob": 0.06,
		"obs_baseline_wander_enabled": True, "obs_baseline_wander_prob": 0.08,
	}
	for name in (
		"spike", "clipping", "quantization", "censoring", "stuck",
		"duplicate", "jitter", "rounding",
	):
		noisy[f"obs_{name}_prob"] = 0.0
	artifact = {
		"obs_noise_family": "random",
		"obs_noise_family_weights": all_noise,
		"obs_noise_snr_range": (30.0, 130.0),
		"obs_bias_drift_enabled": True, "obs_bias_drift_prob": 0.10,
		"obs_gain_drift_enabled": True, "obs_gain_drift_prob": 0.08,
		"obs_baseline_wander_enabled": True, "obs_baseline_wander_prob": 0.10,
		"obs_spike_enabled": True, "obs_spike_prob": 0.12,
		"obs_clipping_enabled": True, "obs_clipping_prob": 0.12,
		"obs_quantization_enabled": True, "obs_quantization_prob": 0.16,
		"obs_censoring_enabled": True, "obs_censoring_prob": 0.06,
		"obs_stuck_enabled": True, "obs_stuck_prob": 0.08,
		"obs_duplicate_enabled": True, "obs_duplicate_prob": 0.04,
		"obs_jitter_enabled": True, "obs_jitter_prob": 0.05,
		"obs_rounding_enabled": True, "obs_rounding_prob": 0.10,
	}
	return {"clean": clean, "noisy": noisy, "artifact": artifact}


def _default_vol_model_weights() -> Dict[str, float]:
	return {"constant": 0.25, "atomic_shape": 0.25, "garch": 0.30, "gjr_garch": 0.20}


def _default_stuck_mode_weights() -> Dict[str, float]:
	return {"last_value": 0.40, "zero": 0.15, "sentinel": 0.10, "railed": 0.15, "drift": 0.20}


def _default_dropout_mode_weights() -> Dict[str, float]:
	return {"zero": 0.20, "nan": 0.30, "forward_fill": 0.35, "interpolated": 0.15}


def _default_cp_type_weights() -> Dict[str, float]:
	return {"level": 0.30, "slope": 0.15, "variance": 0.15, "seasonal": 0.10, "combined": 0.30}


def _default_lrd_target_weights() -> Dict[str, float]:
	return {"level": 0.50, "volatility": 0.30, "both": 0.20}


def _default_motif_shape_method_weights() -> Dict[str, float]:
	return {"linear": 0.50, "pchip": 0.50, "piecewise_constant": 0.0}


def _default_calendar_archetype_weights() -> Dict[str, float]:
	return {
		"weekly_workweek": 0.25,
		"weekly_free": 0.10,
		"daily_24": 0.20,
		"daily_12": 0.15,
		"daily_phases": 0.20,
		"monthly_28": 0.10,
	}


def _default_periodic_duty_weights() -> Dict[str, float]:
	return {"narrow": 0.25, "medium": 0.50, "wide": 0.25}


def _default_periodic_duty_ranges() -> Dict[str, Tuple[float, float]]:
	return {"narrow": (0.05, 0.18), "medium": (0.18, 0.55), "wide": (0.55, 0.92)}


def _default_motif_spike_kernel_weights() -> Dict[str, float]:
	return {
		"gaussian": 0.45,
		"triangle": 0.20,
		"half_sine": 0.20,
		"double_exp": 0.15,
	}


_CALENDAR_ARCHETYPES: Dict[str, Dict[str, Any]] = {
	"weekly_workweek": {
		"n_slots": 7,
		"count_pattern": "workweek_5_2",
		"layout_weights": {"contiguous_blocks": 0.75, "rotated_blocks": 0.20, "random_assignment": 0.05},
		"shape_overrides": {
			"schedule_motif_shape_bridge_prob": 0.30,
			"schedule_motif_shape_method_weights": {"linear": 0.20, "pchip": 0.20, "piecewise_constant": 0.60},
		},
	},
	"weekly_free": {
		"n_slots": 7,
		"count_pattern": "weekend_2_5",
		"layout_weights": {"contiguous_blocks": 0.70, "rotated_blocks": 0.20, "random_assignment": 0.10},
		"shape_overrides": {
			"schedule_motif_shape_bridge_prob": 0.35,
			"schedule_motif_shape_method_weights": {"linear": 0.25, "pchip": 0.25, "piecewise_constant": 0.50},
		},
	},
	"daily_24": {
		"n_slots": 24,
		"count_pattern": "balanced_3",
		"layout_weights": {"contiguous_blocks": 0.45, "rotated_blocks": 0.20, "clustered_runs": 0.20, "alternating": 0.10, "random_assignment": 0.05},
		"shape_overrides": {
			"schedule_motif_shape_bridge_prob": 0.45,
			"schedule_motif_shape_method_weights": {"linear": 0.30, "pchip": 0.35, "piecewise_constant": 0.35},
		},
	},
	"daily_12": {
		"n_slots": 12,
		"count_pattern": "balanced_3",
		"layout_weights": {"contiguous_blocks": 0.45, "rotated_blocks": 0.20, "clustered_runs": 0.20, "alternating": 0.10, "random_assignment": 0.05},
		"shape_overrides": {
			"schedule_motif_shape_bridge_prob": 0.45,
			"schedule_motif_shape_method_weights": {"linear": 0.30, "pchip": 0.35, "piecewise_constant": 0.35},
		},
	},
	"daily_phases": {
		"n_slots": 6,
		"count_pattern": "balanced_3",
		"layout_weights": {"contiguous_blocks": 0.40, "rotated_blocks": 0.25, "clustered_runs": 0.20, "palindrome": 0.10, "random_assignment": 0.05},
		"shape_overrides": {
			"schedule_motif_shape_bridge_prob": 0.75,
			"schedule_motif_shape_method_weights": {"linear": 0.25, "pchip": 0.60, "piecewise_constant": 0.15},
		},
	},
	"monthly_28": {
		"n_slots": 28,
		"count_pattern": "work_20_8",
		"layout_weights": {"contiguous_blocks": 0.55, "rotated_blocks": 0.20, "clustered_runs": 0.15, "random_assignment": 0.10},
		"shape_overrides": {
			"schedule_motif_shape_bridge_prob": 0.35,
			"schedule_motif_shape_method_weights": {"linear": 0.25, "pchip": 0.25, "piecewise_constant": 0.50},
		},
	},
}


@dataclass
class GeneratorConfig:
	"""Full configuration for the synthetic time series generator."""

	# ---- Dataset Geometry ----
	C: int = 1024
	H: int = 128
	N_samples: int = 10
	stride: Optional[int] = None
	# Auditable primary generative law selected by the mixture preset.
	probabilistic_law: str = "unspecified"
	# Optional within-law subtype. This keeps specialized recurrence semantics
	# auditable without pretending that they are separate probabilistic laws.
	probabilistic_subtype: str = "default"
	# Opt-in canonical-process bank. Historical presets leave this disabled.
	canonical_process_type: str = "none"
	canonical_visible_cycle_band_weights: Dict[str, float] = field(default_factory=lambda: {
		"very_fast": 0.10, "fast": 0.20, "medium": 0.20,
		"slow": 0.40, "near_context": 0.10,
	})
	canonical_visible_cycle_ranges: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
		"very_fast": (16.0, 64.0), "fast": (8.0, 16.0),
		"medium": (4.0, 8.0), "slow": (2.0, 4.0),
		"near_context": (4.0 / 3.0, 2.0),
	})
	canonical_pulse_width_fraction_range: Tuple[float, float] = (0.003, 0.015)
	canonical_events_per_context_range: Tuple[int, int] = (4, 24)

	# ---- Module Toggles ----
	seasonality_enabled: bool = True
	clock_enabled: bool = True
	latent_calendar_enabled: bool = False  # LatentCalendarLayer (post-FM)
	trend_enabled: bool = True
	fm_enabled: bool = True
	am_enabled: bool = True
	changepoint_enabled: bool = True
	ar_residual_enabled: bool = True
	long_range_enabled: bool = True
	intermittency_enabled: bool = True
	scale_offset_enabled: bool = True
	observation_enabled: bool = True
	impulse_enabled: bool = True

	# ---- Seasonality (PeriodicLayer) ----
	# Legacy uniform count range. The explicit categorical hierarchy below is
	# preferred because it can represent genuinely non-seasonal rows.
	n_seasonal_range: Tuple[int, int] = (1, 6)
	seasonal_component_count_weights: Optional[Dict[int, float]] = field(
		default_factory=lambda: {0: 0.30, 1: 0.45, 2: 0.20, 3: 0.04, 4: 0.01}
	)
	seasonal_period_source_weights: Dict[str, float] = field(
		default_factory=lambda: {
			"absolute_steps": 0.30, "visible_cycles": 0.60, "near_context": 0.10,
		}
	)
	seasonal_absolute_period_range: Tuple[float, float] = (4.0, 512.0)
	seasonal_visible_cycle_band_weights: Dict[str, float] = field(
		default_factory=lambda: {"slow": 0.35, "medium": 0.45, "fast": 0.20}
	)
	seasonal_visible_cycle_ranges: Dict[str, Tuple[float, float]] = field(
		default_factory=lambda: {
			"slow": (1.5, 4.0), "medium": (4.0, 16.0), "fast": (16.0, 128.0),
		}
	)
	seasonal_near_context_visible_cycles_range: Tuple[float, float] = (0.75, 1.50)
	# Harmonics are dependent children and are not counted as independent laws.
	seasonal_harmonic_attach_prob: float = 0.25
	seasonal_harmonic_order_range: Tuple[int, int] = (2, 4)
	period_jitter_pct: float = 0.05
	seasonal_B: float = 1.0
	seasonal_L_base: float = 0.4
	seasonal_K_auto: bool = True
	seasonal_K: int = 8
	seasonal_method: str = "random"
	seasonal_weight_decay_range: Tuple[float, float] = (0.15, 0.95)
	seasonal_weight_permute_prob: float = 0.3
	phase_accumulation_enabled: bool = True
	evolving_seasonal_enabled: bool = True
	evolving_seasonal_prob: float = 0.3
	# Richer alpha trajectory: K and L are now sampled per-row rather than
	# the old K=3, L=0.0003 monotone smooth curve (rank-1 under T=9728).
	evolving_seasonal_alpha_K_range: Tuple[int, int] = (3, 10)
	evolving_seasonal_alpha_L_range: Tuple[float, float] = (0.0005, 0.005)
	# Optional three-cycle mixing for genuinely three-regime rows.
	evolving_seasonal_three_cycle_prob: float = 0.25
	min_visible_cycles: float = 2.0

	# Period selection is log-uniform over [2, T], visibility-weighted.
	# Soft visibility prior: sigmoid steepness — higher means sharper cutoff.
	seasonal_visibility_softness: float = 3.0

	# Partial long-cycle inclusion: periods visible in T but not fully in C.
	# Included with this probability; amplitude is dampened when included.
	seasonal_partial_long_prob: float = 0.3
	seasonal_partial_long_amp_range: Tuple[float, float] = (0.15, 0.5)

	# Log-space deduplication: periods within this relative threshold are merged.
	seasonal_log_dedup_threshold: float = 0.05

	# Targeted beat-series prior: explicitly sample close seasonal period
	# pairs that survive deduplication. Defaults are off/backward-compatible.
	seasonal_close_pair_prob: float = 0.0
	seasonal_close_pair_rel_delta_range: Tuple[float, float] = (0.02, 0.10)
	seasonal_close_pair_amp_balance_range: Tuple[float, float] = (0.5, 2.0)
	seasonal_close_pair_dedup_exempt: bool = False

	# Jitter: log-normal with this probability, uniform ±period_jitter_pct otherwise.
	seasonal_lognormal_jitter_prob: float = 0.25
	seasonal_lognormal_jitter_sigma: float = 0.15

	# Amplitude weighting prior across components.
	seasonal_weight_mode: str = "random"  # geometric_decay | dirichlet | dominant_scale
	seasonal_weight_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"geometric_decay": 0.40, "dirichlet": 0.35, "dominant_scale": 0.25}
	)
	seasonal_dirichlet_alpha_range: Tuple[float, float] = (0.5, 3.0)
	seasonal_dominant_weight_range: Tuple[float, float] = (0.40, 0.70)

	# Cross-scale multiplicative interaction between slow and fast components.
	seasonal_cross_scale_prob: float = 0.15
	seasonal_cross_scale_depth_range: Tuple[float, float] = (0.1, 0.4)

	# ---- Seasonal Spike Overlay (inside PeriodicLayer) ----
	# A rigid, narrow, triangular spike pattern baked into ONE seasonal cycle
	# per row. Deliberately violates the cycle's Lipschitz bound at a handful
	# of phase positions (morning-peak / shift-change / lunch-rush style),
	# composes with evolving-seasonal mixing (same overlay on all sampled
	# cycles so α-mixing leaves the spikes intact), and rides through FM warp
	# with the rest of seasonality. Positions, widths, amplitudes, and sign
	# are sampled once per row and repeat identically in every tile of the
	# chosen cycle.
	#
	# Placement is bridge-safe: each triangle is zero at center±half+1, and
	# centers are restricted to [half+1, P-2-half] so cycle[0] and cycle[-1]
	# are untouched and seamless tiling is preserved.
	#
	# Count-mode guard: when intermittency_enabled and intermittency_mode is
	# a count/point-process family, the sign is forced positive regardless
	# of seasonal_spike_negative_prob.
	seasonal_spike_enabled: bool = False
	seasonal_spike_prob: float = 0.0  # per-row
	seasonal_spike_n_range: Tuple[int, int] = (1, 3)  # spikes per cycle
	seasonal_spike_width_frac_range: Tuple[float, float] = (0.005, 0.04)  # of P
	# Legacy uniform amplitude range. Kept for backward compatibility but
	# superseded by seasonal_spike_amplitude_log_range when use_log_amplitude
	# is True (see _sample_kernel_amplitude). Units: × seasonal_B.
	seasonal_spike_amplitude_range: Tuple[float, float] = (1.2, 4.0)
	# Log-uniform amplitude over [lo, hi]. Default covers small-to-large
	# events (1×–20× cycle scale). Used when seasonal_spike_use_log_amplitude
	# is True (default). With probability seasonal_spike_extreme_prob, sample
	# from the extreme tail [extreme_lo, extreme_hi] to cover Black-Friday-
	# class events.
	seasonal_spike_use_log_amplitude: bool = True
	seasonal_spike_amplitude_log_range: Tuple[float, float] = (1.0, 20.0)
	seasonal_spike_extreme_prob: float = 0.05
	seasonal_spike_extreme_range: Tuple[float, float] = (20.0, 100.0)
	# Magnitude–width coupling: width *= 1 + coupling * log(|amp|).
	# Large events tend to also be wider in real data; coupling=0 disables.
	seasonal_spike_width_amp_coupling: float = 0.02
	seasonal_spike_negative_prob: float = 0.25  # per-spike sign
	seasonal_spike_min_period: int = 12  # eligibility gate
	# Kernel pool for the seasonal spike. Default Gaussian (smooth, no
	# Lipschitz cusp). Triangular and exponential variants available with
	# low weight for shape diversity. Shared with EventMixTemplate via
	# _render_kernel.
	seasonal_spike_kernel_weights: Dict[str, float] = field(
		default_factory=lambda: {
			"gaussian": 0.55,
			"triangle": 0.20,
			"half_sine": 0.15,
			"double_exp": 0.10,
		}
	)

	# ---- Clock Layer (ClockLayer) ----
	# Latent recurrence with explicit fast / medium / slow band priors.
	clock_n_bands_range: Tuple[int, int] = (1, 3)
	clock_fast_band_range: Tuple[float, float] = (0.01, 0.06)  # as fraction of T
	clock_medium_band_range: Tuple[float, float] = (0.06, 0.20)  # as fraction of T
	clock_slow_band_range: Tuple[float, float] = (0.20, 0.70)  # as fraction of T
	clock_backbone_prob: float = 0.6
	clock_backbone_amp_range: Tuple[float, float] = (0.10, 0.50)
	clock_backbone_additive_prob: float = 0.6  # vs multiplicative
	# Phase-local effects and motifs are now handled by LatentCalendarLayer
	# (EventMixTemplate) — they are not repeated here to avoid redundancy.

	# ---- LatentCalendarLayer ----
	# Phase-template abstraction with no calendar labels or fixed time-unit
	# ratios. Each component samples a latent cycle length P, a phase template,
	# and an application mode. Optional coupling to seasonal periods now uses
	# a neutral ratio prior rather than hand-picked calendar divisors.
	schedule_n_components_range: Tuple[int, int] = (1, 4)
	# Period coupling: with probability schedule_period_coupling_prob, a
	# component period is derived from an existing seasonal period using a
	# sampled ratio. This preserves nested latent cycles while avoiding fixed
	# hour/day/week-style divisors.
	schedule_period_coupling_prob: float = 0.35
	# Coupling may use an already-sampled latent basis as its parent, so exact
	# structural relationships remain available when seasonality is disabled.
	schedule_coupling_source_weights: Dict[str, float] = field(
		default_factory=lambda: {"latent_basis": 0.70, "seasonal": 0.30}
	)
	schedule_period_ratio_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"log_uniform": 0.55, "integer": 0.30, "rational": 0.15}
	)
	schedule_period_ratio_range: Tuple[float, float] = (1.25, 32.0)
	schedule_period_integer_ratio_range: Tuple[int, int] = (2, 32)
	schedule_period_rational_num_range: Tuple[int, int] = (2, 32)
	schedule_period_rational_den_range: Tuple[int, int] = (1, 12)
	# Jitter applies only to the log-uniform/jittered ratio branch. Exact
	# integer and rational branches remain exact by definition.
	schedule_period_ratio_jitter_sigma: float = 0.18
	schedule_period_coupling_direction_weights: Dict[str, float] = field(
		default_factory=lambda: {"subcycle": 0.70, "supercycle": 0.30}
	)
	schedule_period_max_coupling_attempts: int = 10
	# Exact rational/integer relationships must complete their joint recurrence
	# within this multiple of the observed context.
	schedule_commensurate_max_joint_period_frac_of_context: float = 1.0
	# Visibility floors (item 5): for a no-covariate FM, multi-slot templates
	# need enough visible cycles to be inferable from values alone. Below
	# T/P >= 3 a non-motif schedule template is essentially a one-shot pattern
	# the model cannot learn to extrapolate; below T/P >= 5 a multi-slot
	# motif's slot grammar is not learnable.
	schedule_generic_min_visible_cycles: float = 3.0
	schedule_motif_min_visible_cycles: float = 5.0
	schedule_template_type_weights: Dict[str, float] = field(
		default_factory=lambda: {"slot": 0.38, "piecewise": 0.24, "event_mix": 0.33, "canonical_wave": 0.05}
	)
	# CanonicalWaveTemplate is a conservative, explicit waveform branch for
	# simple geometric recurrences (square, triangle, sawtooth, sine).  It is
	# intentionally low-probability in foundation configs so these clean shapes
	# appear as useful primitives, not a dominant synthetic artifact.
	schedule_canonical_wave_shape_weights: Dict[str, float] = field(
		default_factory=lambda: {"square": 0.35, "triangle": 0.35, "sawtooth": 0.15, "sine": 0.15}
	)
	schedule_canonical_wave_amplitude_range: Tuple[float, float] = (0.25, 1.25)
	schedule_canonical_wave_bias_range: Tuple[float, float] = (-0.15, 0.15)
	schedule_canonical_wave_duty_range: Tuple[float, float] = (0.30, 0.70)
	# Optional closed-set calendar-like archetypes for MotifSlotTemplate. These
	# priors choose slot counts and layouts such as 5/2 weekly or daily phase
	# partitions while still sampling periods in index steps from configured
	# slot-width values and validating visibility before use.
	schedule_calendar_motif_prob: float = 0.0
	# Optional horizon-overlap conditioning for event kernels. This is used by
	# few-repeat long-cycle branches to force at least one event/spike/drop near
	# the forecast window C:C+H, instead of letting all salient events fall only
	# inside the context or far beyond the horizon.
	schedule_event_forecast_overlap_prob: float = 0.0
	schedule_event_forecast_overlap_region: Tuple[float, float] = (-0.25, 1.25)
	schedule_calendar_archetype_weights: Dict[str, float] = field(default_factory=_default_calendar_archetype_weights)
	schedule_calendar_slot_width_values: Tuple[int, ...] = (4, 6, 8, 12, 16, 24, 32)
	schedule_calendar_slot_width_jitter_prob: float = 0.0
	# Convex latent-calendar mixture. Every sampled phase template is rendered as
	# a basis function, then basis functions are mixed by a sampled gate. This
	# keeps the layer frequency-agnostic: periods are sampled in steps from
	# scale-free priors / neutral ratios, never from named day/week/month units.
	# Final application of the mixed latent-calendar field to the signal.
	schedule_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"additive": 0.50, "multiplicative": 0.35, "gate": 0.15}
	)
	# Mixer family for the latent bases. ``periodic`` is the explicit square-wave
	# / duty-cycle gate: for K=2 it yields [g(t), 1-g(t)]; for K>2 it yields
	# softened periodic categorical windows. ``soft`` uses smooth atomic logits;
	# ``cycle_snapped`` makes the logits piecewise constant over latent cycles.
	schedule_mixer_gate_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"periodic": 0.35, "soft": 0.45, "cycle_snapped": 0.20}
	)
	# Optional fixed periodic mixer controls. Leave as None to sample from the
	# ranges below; set both to reproduce a specific period/duty-cycle gate.
	schedule_gate_fixed_period: Optional[float] = None
	schedule_gate_fixed_duty_cycle: Optional[float] = None
	schedule_gate_period_range: Tuple[int, int] = (8, 512)
	schedule_gate_period_mode: str = "context_visible_cycles"
	schedule_gate_visible_cycle_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"few_repeat": 0.25, "normal": 0.45, "fast": 0.30}
	)
	schedule_gate_visible_cycle_ranges: Dict[str, Tuple[float, float]] = field(
		default_factory=lambda: {
			"few_repeat": (1.5, 3.0),
			"normal": (3.0, 24.0),
			"fast": (24.0, 128.0),
		}
	)
	schedule_gate_visible_cycle_sampling: str = "log_uniform"
	schedule_gate_min_period: int = 8
	schedule_gate_max_period_frac_of_context: float = 0.95
	schedule_gate_period_sampling: str = "log_uniform"
	# Soft-gating degree. Low temperatures approximate hard component selection,
	# medium temperatures create motif blends, and high temperatures approach
	# smooth ensemble averaging. All gates remain convex: sum_k w_k(t)=1.
	schedule_gate_temperature_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"hard": 0.20, "medium": 0.55, "soft": 0.25}
	)
	schedule_gate_temperature_ranges: Dict[str, Tuple[float, float]] = field(
		default_factory=lambda: {
			"hard": (0.05, 0.20),
			"medium": (0.20, 0.80),
			"soft": (0.80, 3.00),
		}
	)
	schedule_gate_logit_scale_range: Tuple[float, float] = (0.5, 4.0)
	schedule_gate_bias_scale_range: Tuple[float, float] = (0.0, 1.5)
	schedule_gate_K_range: Tuple[int, int] = (3, 10)
	schedule_gate_L_range: Tuple[float, float] = (0.0008, 0.006)
	# Duty-cycle shape for the periodic mixer family.
	schedule_gate_duty_mode_weights: Dict[str, float] = field(default_factory=_default_periodic_duty_weights)
	schedule_gate_duty_ranges: Dict[str, Tuple[float, float]] = field(default_factory=_default_periodic_duty_ranges)
	schedule_gate_edge_softness_range: Tuple[float, float] = (10.0, 30.0)
	# Log-uniform strength: different phase-grammar components in the same
	# row can span ~100x in magnitude without tying that spread to named
	# temporal units or dataset-specific events.
	schedule_strength_log_range: Tuple[float, float] = (0.1, 10.0)
	# Rendered latent-effect validation. Structural calendar templates are
	# expected to contribute observable variation; near-constant basis/effect
	# draws are resampled inside LatentCalendarLayer before application.
	schedule_effect_validation_enabled: bool = True
	schedule_effect_max_retries: int = 12
	schedule_effect_near_constant_rtol: float = 1e-10
	schedule_effect_near_constant_atol: float = 1e-12
	# Structural typing for SlotTemplate/PiecewiseTemplate/EventMixTemplate.
	# Types are reusable latent phase symbols. Exact sharing is retained, but
	# the default cardinality prior is broadened beyond 2/3-type calendars.
	schedule_typed_n_types_weights: Dict[int, float] = field(
		default_factory=lambda: {1: 0.08, 2: 0.22, 3: 0.22, 4: 0.18, 5: 0.14, 6: 0.10, 8: 0.06}
	)
	# SlotTemplate
	schedule_slot_n_slots_range: Tuple[int, int] = (3, 12)
	# Structural slot grammars are rendered on the observation grid. Periods
	# are chosen as n_slots * integer slot_width, with this minimum width.
	schedule_slot_min_samples_per_slot: int = 4
	# Coupled structural periods are accepted only when grid alignment can
	# preserve the proposed period to within this relative error; otherwise the
	# coupling attempt is retried/falls back to an independent feasible draw.
	schedule_structural_period_max_grid_snap_rel: float = 0.10
	schedule_slot_sparsity_range: Tuple[float, float] = (0.1, 0.7)  # fraction of active slots
	schedule_slot_B_range: Tuple[float, float] = (0.2, 1.5)  # per-type level magnitude
	# Structure-focused curriculum helpers.  These are disabled by default and
	# only used by explicit structural-zero / low-duty branches.
	schedule_slot_positive_only: bool = False
	# Optional exact slot-level active-fraction control.  When set, SlotTemplate
	# becomes a two-type structural gate with a prescribed fraction of active
	# slots.  This is used for low-duty periodic windows without invoking
	# IntermittencyLayer semantics.
	schedule_slot_active_frac_range: Optional[Tuple[float, float]] = None
	schedule_zero_symbol_prob: float = 0.0
	schedule_zero_symbol_min_slots: int = 1
	schedule_zero_symbol_max_frac: float = 0.50
	schedule_zero_transition: str = "hard"  # hard | mixed (metadata only for now)
	# PiecewiseTemplate
	schedule_piecewise_n_blocks_range: Tuple[int, int] = (2, 6)
	schedule_piecewise_level_range: Tuple[float, float] = (-1.5, 1.5)
	# Grid-aligned structural blocks: every piecewise block receives at least
	# this many observed samples and integer block lengths sum exactly to P.
	schedule_piecewise_min_block_samples: int = 4
	# EventMixTemplate
	schedule_event_n_range: Tuple[int, int] = (1, 7)
	# Legacy uniform amplitude range; superseded by the log-uniform path
	# when schedule_event_use_log_amplitude=True.
	schedule_event_amplitude_range: Tuple[float, float] = (0.3, 2.0)
	schedule_event_use_log_amplitude: bool = True
	schedule_event_amplitude_log_range: Tuple[float, float] = (0.3, 10.0)
	schedule_event_extreme_prob: float = 0.05
	schedule_event_extreme_range: Tuple[float, float] = (10.0, 50.0)
	schedule_event_width_amp_coupling: float = 0.02
	schedule_event_width_range: Tuple[float, float] = (0.02, 0.15)  # fraction of cycle
	# Structural EventMix support is realized on the observation grid. This is
	# the minimum full kernel-window width in observed samples.
	schedule_event_min_width_samples: int = 4
	# Optional explicit event waveform/width/placement controls for targeted
	# anomaly-burst, promotion-spike, and horizon-tail branches.
	schedule_event_waveform_weights: Optional[Dict[str, float]] = None
	schedule_event_width_steps_range: Optional[Tuple[int, int]] = None
	schedule_event_period_steps_range: Optional[Tuple[int, int]] = None
	schedule_event_anchor_mode: str = "phase_random"  # phase_random | forecast_overlap | forecast_tail
	schedule_event_tail_peak_offset_range: Tuple[int, int] = (-64, -8)
	schedule_event_single_shot_prob: float = 0.0
	schedule_event_positive_only: bool = False
	# Per-type sign for typed events: probability that a type's sign is
	# negative. Independent of within-template event count.
	schedule_event_type_negative_prob: float = 0.4
	# Probability that a type uses a 2-waveform mix instead of a single
	# waveform (kept from legacy behaviour, but now per-type rather than
	# per-event).
	schedule_event_type_mix_prob: float = 0.3
	# Event centres are sampled by a phase point process rather than a fixed
	# equal-spacing grid. The processes below cover independent, clustered,
	# inhibited, and irregular grammar-derived placements.
	schedule_event_center_process_weights: Dict[str, float] = field(
		default_factory=lambda: {
			"uniform": 0.30,
			"clustered": 0.25,
			"inhibited": 0.20,
			"dirichlet_gaps": 0.25,
		}
	)
	schedule_event_center_cluster_std_range: Tuple[float, float] = (0.015, 0.12)
	schedule_event_center_min_separation_range: Tuple[float, float] = (0.02, 0.20)
	schedule_event_center_gap_alpha_range: Tuple[float, float] = (0.25, 3.0)

	# Optional cycle-level template switching. This is the explicit rupture
	# mechanism: the latent phase grammar can change at cycle boundaries.
	schedule_cycle_state_enabled: bool = True
	schedule_cycle_state_prob: float = 0.25
	schedule_cycle_state_n_states_range: Tuple[int, int] = (2, 4)
	schedule_cycle_state_dwell_cycles_range: Tuple[int, int] = (2, 12)

	# MotifSlotTemplate: true symbolic motifs where each latent symbol renders
	# a genuinely different within-slot sub-shape. The motif grammar is
	# sampled scale-free: N slots per cycle, variable-cardinality latent
	# symbols, randomized layout, and sub-shape
	# resolution derived from period / N rather than absolute lengths.
	schedule_motif_period_frac_range: Tuple[float, float] = (0.01, 0.50)
	schedule_motif_visible_cycles_range: Tuple[float, float] = (5.0, 80.0)
	schedule_motif_n_slots_range: Tuple[int, int] = (3, 24)
	# Motif periods are also grid-aligned: P = n_slots * integer slot_width.
	schedule_motif_min_samples_per_slot: int = 4
	schedule_motif_min_slot_frac_of_period: float = 0.03
	schedule_motif_max_slot_frac_of_period: float = 0.50
	schedule_motif_three_shape_prob: float = 0.45  # legacy name; now means >=3-symbol branch pressure
	schedule_motif_majority_frac_range: Tuple[float, float] = (0.55, 0.90)
	schedule_motif_balanced_prob: float = 0.25
	schedule_motif_three_shape_alpha_range: Tuple[float, float] = (0.4, 2.5)
	schedule_motif_three_shape_majority_bias_prob: float = 0.60
	schedule_motif_layout_weights: Dict[str, float] = field(
		default_factory=lambda: {
			"contiguous_blocks": 0.20,
			"rotated_blocks": 0.12,
			"clustered_runs": 0.18,
			"random_assignment": 0.20,
			"alternating": 0.15,
			"palindrome": 0.05,
			"bursty_runs": 0.10,
		}
	)
	schedule_motif_shape_B_range: Tuple[float, float] = (0.5, 1.5)
	schedule_motif_shape_L_base_range: Tuple[float, float] = (0.15, 0.70)
	schedule_motif_shape_K_jitter_range: Tuple[float, float] = (0.75, 1.25)
	schedule_motif_symbol_scale_ratio_range: Tuple[float, float] = (0.5, 2.5)
	schedule_motif_symbol_offset_ratio_range: Tuple[float, float] = (-0.75, 0.75)
	schedule_motif_symbol_negative_scale_prob: float = 0.15
	# Probability that a motif sub-shape returns to its starting value at the
	# slot edge. Lower values produce sustained terraces and ramps across slots.
	schedule_motif_shape_bridge_prob: float = 0.70
	# Compatibility scalar: "random" samples from method_weights; a specific
	# method forces all motif sub-shapes to that interpolation branch.
	schedule_motif_shape_method: str = "random"  # random | linear | pchip | piecewise_constant
	schedule_motif_shape_method_weights: Dict[str, float] = field(default_factory=_default_motif_shape_method_weights)
	# Mixed segment rendering and explicit anchor jumps for sharp recurrent
	# motifs. Defaults preserve legacy behaviour unless a branch opts in.
	schedule_motif_shape_method_mode: str = "single"  # single | mixed
	schedule_motif_shape_segment_method_weights: Optional[Dict[str, float]] = None
	schedule_motif_shape_jump_prob: float = 0.0
	schedule_motif_shape_jump_scale_range: Tuple[float, float] = (0.5, 2.5)
	schedule_motif_shape_jump_bypass_L: bool = True
	# Optional large kernels added after shape standardization and before symbol
	# scale/offset. Values are not re-normalized after spike injection.
	schedule_motif_shape_spike_prob: float = 0.0
	schedule_motif_shape_spike_n_range: Tuple[int, int] = (1, 2)
	schedule_motif_shape_spike_amplitude_log_range: Tuple[float, float] = (5.0, 60.0)
	schedule_motif_shape_spike_extreme_prob: float = 0.0
	schedule_motif_shape_spike_extreme_range: Tuple[float, float] = (60.0, 250.0)
	schedule_motif_shape_spike_width_range: Tuple[float, float] = (0.02, 0.15)
	schedule_motif_shape_spike_negative_prob: float = 0.30
	schedule_motif_shape_spike_kernel_weights: Dict[str, float] = field(default_factory=_default_motif_spike_kernel_weights)
	schedule_motif_shape_spike_post_scale_cap: Optional[float] = None
	schedule_motif_min_shape_distance: float = 0.35
	schedule_motif_max_shape_corr: float = 0.85
	schedule_motif_distinct_retry: int = 8

	# ---- Trend ----
	trend_type: str = "random"
	trend_type_weights: Dict[str, float] = field(default_factory=_default_trend_weights)
	trend_B: float = 2.0
	trend_L: float = 0.008
	trend_K: int = 5  # legacy scalar (fallback)
	trend_K_range: Optional[Tuple[int, int]] = (3, 10)  # per-row sample if set
	trend_method: str = "pchip"
	# Random walk
	rw_drift_range: Tuple[float, float] = (-0.002, 0.002)
	rw_vol_range: Tuple[float, float] = (0.01, 0.30)
	rw_geometric_prob: float = 0.05
	rw_log_clip_magnitude: float = 8.0
	rw_drift_atomic_modulation: bool = True
	# Linear
	linear_slope_range: Tuple[float, float] = (-0.02, 0.02)
	linear_intercept_range: Tuple[float, float] = (-2.0, 2.0)
	# Piecewise linear
	pwl_n_segments_range: Tuple[int, int] = (2, 6)
	pwl_slope_range: Tuple[float, float] = (-0.03, 0.03)
	pwl_continuity: bool = True
	# Step function
	step_n_levels_range: Tuple[int, int] = (2, 7)
	step_level_B: float = 3.0
	step_dwell_time_min: int = 20
	step_transition_steps_range: Tuple[int, int] = (1, 10)
	# Markov-like flat state trend primitive. Defaults are inactive unless
	# trend_type="markov_step_states".
	markov_step_n_states_range: Tuple[int, int] = (2, 6)
	markov_step_state_values_mode: str = "sampled"  # sampled | fixed_grid
	markov_step_state_value_range: Tuple[float, float] = (-3.0, 3.0)
	markov_step_fixed_values: Tuple[float, ...] = (-2.0, 0.0, 1.5, 3.0)
	markov_step_dwell_range: Tuple[int, int] = (16, 128)
	markov_step_transition_steps_range: Tuple[int, int] = (0, 1)
	markov_step_revisit_prob: float = 0.75

	# Optional horizon-aware placement for piecewise-linear breaks.
	pwl_break_forecast_overlap_prob: float = 0.0
	pwl_break_region: Tuple[float, float] = (-0.50, 1.00)
	# Logistic
	logistic_K_range: Tuple[float, float] = (2.0, 10.0)
	logistic_rate_range: Tuple[float, float] = (0.003, 0.03)
	logistic_midpoint_frac_range: Tuple[float, float] = (0.2, 0.8)
	logistic_floor_range: Tuple[float, float] = (-1.0, 0.5)
	logistic_K_drift: bool = True
	logistic_variant: str = "random"
	# Exponential
	exp_rate_range: Tuple[float, float] = (-0.005, 0.005)
	exp_amplitude_range: Tuple[float, float] = (0.5, 3.0)
	exp_rate_modulation: bool = True
	exp_clip_magnitude: float = 50.0
	# Mean-reverting (OU)
	ou_theta_range: Tuple[float, float] = (0.005, 0.20)
	ou_mu_B: float = 3.0
	ou_mu_drift: bool = True
	ou_sigma_range: Tuple[float, float] = (0.05, 0.5)
	# Damped linear
	damped_phi_range: Tuple[float, float] = (0.80, 0.995)
	damped_slope_range: Tuple[float, float] = (-0.02, 0.02)
	damped_noise_std: float = 0.05

	# ---- FM ----
	fm_depth: float = 0.15
	fm_L: float = 0.005  # legacy scalar (fallback)
	fm_K_auto: bool = True  # legacy auto (fallback)
	fm_K: int = 5  # legacy scalar (fallback)
	# Per-row-sampled K and L for richer primitive shape diversity.
	fm_K_range: Optional[Tuple[int, int]] = (5, 14)
	fm_L_range: Optional[Tuple[float, float]] = (0.002, 0.012)
	# FM scope: decouple warp from seasonality. Options:
	#   "seasonality_only" — legacy, only warp when seasonality_enabled
	#   "pre_trend"        — warp signal before trend/impulse/CP stages
	#   "always"           — warp whenever fm_enabled, regardless of seasonality
	fm_scope: str = "pre_trend"

	# Explicit latent driver + delayed-copy composition. This differs from AR
	# residuals and observation echo because the lagged signal shares the same
	# structured latent driver. Defaults are off/backward-compatible.
	lagged_driver_enabled: bool = False
	lagged_driver_prob: float = 0.0
	lagged_driver_lag_range: Tuple[int, int] = (2, 64)
	lagged_driver_n_lags_range: Tuple[int, int] = (1, 1)
	lagged_driver_direct_weight_range: Tuple[float, float] = (0.3, 1.2)
	lagged_driver_delayed_weight_range: Tuple[float, float] = (0.3, 1.5)
	lagged_driver_square_prob: float = 0.25
	lagged_driver_padding_mode: str = "edge"
	lagged_driver_source_weights: Dict[str, float] = field(
		default_factory=lambda: {"seasonal": 0.45, "canonical": 0.35, "motif": 0.20}
	)

	# ---- AM ----
	am_min: float = 0.3
	am_max: float = 2.0
	am_L: float = 0.008  # legacy scalar (fallback)
	am_K_auto: bool = True  # legacy auto (fallback)
	am_K: int = 5  # legacy scalar (fallback)
	am_K_range: Optional[Tuple[int, int]] = (5, 14)
	am_L_range: Optional[Tuple[float, float]] = (0.003, 0.015)

	# ---- Impulse Response ----
	impulse_rate_per_1000_range: Tuple[float, float] = (0.3, 6.0)
	impulse_max: int = 15
	impulse_amplitude_range: Tuple[float, float] = (0.5, 6.0)
	impulse_sign: str = "random"
	impulse_rise_steps_range: Tuple[int, int] = (1, 5)
	impulse_decay_type: str = "random"
	impulse_decay_halflife_range: Tuple[int, int] = (3, 150)
	impulse_cluster_prob: float = 0.2

	# ---- Changepoint ----
	changepoint_rate_per_1000: float = 1.5
	# None = no hard cap; safety fallback kicks in at ratio × expected.
	# Under long T (e.g. 9728), the old hard cap of 10 made the rate knob a
	# dead lever: Poisson(9.728 × rate) is nearly always >= 10 for rate > 1.
	changepoint_max: Optional[int] = None
	changepoint_safety_ratio: float = 3.0
	changepoint_absolute_safety: int = 40
	changepoint_type_weights: Dict[str, float] = field(default_factory=_default_cp_type_weights)
	changepoint_level_shift_B: float = 2.5
	changepoint_slope_change_B: float = 0.015
	changepoint_seasonal_amp_range: Tuple[float, float] = (0.2, 2.5)
	changepoint_noise_var_range: Tuple[float, float] = (0.3, 3.0)
	changepoint_transition_steps_range: Tuple[int, int] = (1, 50)
	changepoint_forecast_overlap_prob: float = 0.0
	changepoint_forecast_region: Tuple[float, float] = (-0.50, 1.00)

	# ---- AR/GARCH Residuals ----
	ar_order_range: Tuple[int, int] = (1, 24)
	ar_ma_order_range: Tuple[int, int] = (0, 6)
	ar_variance_scale: float = 0.25
	# Allows AR/GARCH to act as a primary law when the additive carrier is zero.
	ar_innovation_std_floor: float = 1e-6
	ar_seasonal_enabled: bool = True
	ar_seasonal_prob: float = 0.4
	ar_seasonal_coeff_range: Tuple[float, float] = (-0.9, 0.9)
	ar_vol_model: str = "random"
	ar_vol_model_weights: Dict[str, float] = field(default_factory=_default_vol_model_weights)
	garch_omega_range: Tuple[float, float] = (0.005, 0.10)
	garch_alpha_range: Tuple[float, float] = (0.02, 0.15)
	garch_beta_range: Tuple[float, float] = (0.75, 0.97)
	gjr_gamma_range: Tuple[float, float] = (0.01, 0.10)

	# ---- Long-Range Dependence ----
	lrd_mode: str = "random"
	lrd_hurst_range: Tuple[float, float] = (0.05, 0.98)
	lrd_amplitude_scale: float = 0.25
	# Allows long memory to act as a primary law without a seasonal carrier.
	lrd_signal_std_floor: float = 1e-6
	lrd_target: str = "random"
	lrd_target_weights: Dict[str, float] = field(default_factory=_default_lrd_target_weights)
	arfima_d_range: Tuple[float, float] = (-0.45, 0.45)
	arfima_truncation: int = 100

	# ---- Intermittency ----
	intermittency_mode: str = "random"
	intermittency_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {
			"sparse_continuous": 0.15, "discrete_counts": 0.15,
			"hmm_multistate": 0.10, "zip": 0.15, "zinb": 0.15,
			"hawkes_continuous": 0.10, "croston": 0.10,
			"self_correcting": 0.10,
		}
	)
	sparse_on_fraction_range: Tuple[float, float] = (0.02, 0.90)
	sparse_gate_mode: str = "random"
	sparse_on_duration_shape: float = 2.0
	sparse_off_duration_shape: float = 1.5
	sparse_zero_noise_std: float = 0.01
	# Intermittency-side duty-cycle gate for active/inactive process behavior.
	# This is distinct from schedule application gating, although both share the
	# same helper and metadata schema.
	intermittency_periodic_gate_prob: float = 0.0
	intermittency_periodic_duty_mode_weights: Dict[str, float] = field(default_factory=_default_periodic_duty_weights)
	intermittency_periodic_duty_ranges: Dict[str, Tuple[float, float]] = field(default_factory=_default_periodic_duty_ranges)
	intermittency_periodic_edge_softness_range: Tuple[float, float] = (10.0, 30.0)
	# Legacy absolute period fallback. Prefer context_visible_cycles below so
	# the periodic intermittency prior remains stable when C changes.
	intermittency_periodic_period_range: Tuple[int, int] = (8, 512)
	intermittency_periodic_period_mode: str = "context_visible_cycles"  # context_visible_cycles | absolute_steps
	intermittency_periodic_visible_cycle_mode_weights: Dict[str, float] = field(
		default_factory=lambda: {"few_repeat": 0.25, "normal": 0.45, "fast": 0.30}
	)
	intermittency_periodic_visible_cycle_ranges: Dict[str, Tuple[float, float]] = field(
		default_factory=lambda: {
			"few_repeat": (1.5, 3.0),
			"normal": (3.0, 24.0),
			"fast": (24.0, 128.0),
		}
	)
	intermittency_periodic_visible_cycle_sampling: str = "log_uniform"
	intermittency_periodic_min_period: int = 8
	intermittency_periodic_max_period_frac_of_context: float = 0.95
	# Let periodic off-states affect count/point-process intensities as well
	# as sparse_continuous gates. Exact zeros are important for intermittent
	# demand benchmarks where off-phases should not smear to a low nonzero rate.
	intermittency_periodic_gate_applies_to_counts: bool = True
	intermittency_periodic_exact_zero_prob: float = 0.80
	count_rate_scale_range: Tuple[float, float] = (0.01, 500.0)
	count_family: str = "random"
	count_negbin_r_range: Tuple[float, float] = (0.5, 30.0)
	hmm_n_states_range: Tuple[int, int] = (2, 7)
	hmm_state_persistence_range: Tuple[float, float] = (0.90, 0.998)
	hmm_semi_markov_enabled: bool = True
	hmm_semi_markov_prob: float = 0.4
	hmm_per_state_dynamics: bool = True
	zi_zero_inflate_range: Tuple[float, float] = (0.05, 0.75)
	zi_inflate_L: float = 0.005
	zi_inflate_K: int = 5
	zinb_r_range: Tuple[float, float] = (0.5, 20.0)
	hawkes_baseline_range: Tuple[float, float] = (0.001, 0.3)
	hawkes_alpha_range: Tuple[float, float] = (0.05, 0.85)
	hawkes_beta_range: Tuple[float, float] = (0.3, 5.0)
	hawkes_mark_B: float = 2.5
	hawkes_mark_L: float = 0.3
	croston_interval_mean_range: Tuple[float, float] = (2.0, 40.0)
	croston_size_shape_range: Tuple[float, float] = (0.5, 5.0)
	croston_size_scale_range: Tuple[float, float] = (0.5, 10.0)
	croston_interval_modulation: bool = True
	sc_mu_range: Tuple[float, float] = (0.001, 0.01)
	sc_alpha_range: Tuple[float, float] = (0.1, 2.0)

	# ---- Scale / Offset ----
	scale_log_range: Tuple[float, float] = (-5.0, 10.0)
	offset_mode: str = "relative"
	offset_log_range: Tuple[float, float] = (-1.0, 4.0)
	offset_abs_range: Tuple[float, float] = (-1e5, 1e5)
	scale_offset_prob: float = 0.85
	negative_scale_prob: float = 0.08

	# ---- Observation Layer ----
	# Observation is an independent row-level overlay in calibrated presets.
	observation_profile_mode: str = "legacy"  # legacy | random | fixed
	observation_profile_fixed: str = "clean"
	observation_profile_weights: Dict[str, float] = field(
		default_factory=_default_observation_profile_weights
	)
	observation_profiles: Dict[str, Dict[str, Any]] = field(
		default_factory=_default_observation_profiles
	)
	# Any data-derived physical/sensor calibration uses only the forecast context.
	calibration_reference: str = "context"  # context | full_series

	# Phase 1 — Signal-path
	obs_bias_drift_enabled: bool = False
	obs_bias_drift_prob: float = 0.0
	obs_bias_drift_B_range: Tuple[float, float] = (0.05, 0.5)
	obs_bias_drift_L: float = 0.0005
	obs_bias_drift_K: int = 4
	obs_gain_drift_enabled: bool = False
	obs_gain_drift_prob: float = 0.0
	obs_gain_drift_mode: str = "random"
	obs_gain_drift_range: Tuple[float, float] = (0.80, 1.25)
	obs_gain_drift_L: float = 0.0008
	obs_gain_step_magnitude_range: Tuple[float, float] = (0.85, 1.18)
	obs_gain_reset_interval_range: Tuple[int, int] = (100, 800)
	obs_baseline_wander_enabled: bool = False
	obs_baseline_wander_prob: float = 0.0
	obs_baseline_wander_B_range: Tuple[float, float] = (0.1, 0.8)
	obs_baseline_wander_L: float = 0.0002
	obs_baseline_wander_K: int = 3
	obs_echo_enabled: bool = False
	obs_echo_prob: float = 0.0
	obs_echo_delay_range: Tuple[int, int] = (1, 30)
	obs_echo_alpha_range: Tuple[float, float] = (0.03, 0.20)
	obs_echo_n_range: Tuple[int, int] = (1, 3)

	# Phase 2 — Noise
	obs_noise_family: str = "random"
	obs_noise_family_weights: Dict[str, float] = field(default_factory=_default_noise_weights)
	obs_noise_snr_range: Tuple[float, float] = (3.0, 50.0)
	# Forecasting-safe noise calibration: by default infer sensor noise scale
	# from the observed context only, never from future-horizon target power.
	obs_noise_power_reference: str = "context"  # context | full_series
	# If structural-zero grammar is active, preserve exact zero samples through
	# observation corruption. The mask is captured immediately pre-observation.
	obs_preserve_structural_zeros: bool = False
	obs_structural_zero_policy: str = "measured"  # exact | measured | censored
	obs_student_df_range: Tuple[float, float] = (2.1, 15.0)
	obs_hetero_var_ratio_range: Tuple[float, float] = (0.05, 4.0)
	obs_hetero_L: float = 0.005
	obs_hetero_K: int = 6
	obs_cauchy_contamination_range: Tuple[float, float] = (0.02, 0.15)
	obs_cauchy_scale: float = 0.3
	obs_colored_noise_rho_range: Tuple[float, float] = (0.1, 0.92)
	obs_skew_alpha_range: Tuple[float, float] = (-6.0, 6.0)
	obs_burst_noise_enabled: bool = False
	obs_burst_noise_prob: float = 0.0
	obs_burst_noise_onset_rate: float = 0.003
	obs_burst_noise_len_range: Tuple[int, int] = (5, 60)
	obs_burst_noise_var_mult_range: Tuple[float, float] = (4.0, 25.0)
	obs_spike_enabled: bool = True
	obs_spike_prob: float = 0.35
	obs_spike_rate_range: Tuple[float, float] = (0.0005, 0.025)
	obs_spike_magnitude_range: Tuple[float, float] = (2.0, 40.0)
	obs_spike_direction_bias_range: Tuple[float, float] = (0.2, 0.8)
	obs_spike_decay_enabled: bool = False
	obs_spike_decay_prob: float = 0.0
	obs_spike_decay_halflife_range: Tuple[int, int] = (1, 30)
	obs_spike_rate_time_varying: bool = True
	obs_transient_enabled: bool = False
	obs_transient_prob: float = 0.0
	obs_transient_rate_per_1000: float = 1.5
	obs_transient_duration_range: Tuple[int, int] = (5, 120)
	obs_transient_magnitude_range: Tuple[float, float] = (1.5, 8.0)
	obs_transient_ramp_steps_range: Tuple[int, int] = (0, 5)

	# Phase 3 — Sensor/ADC
	obs_clipping_enabled: bool = True
	obs_clipping_prob: float = 0.22
	obs_clip_mode: str = "random"
	obs_clip_percentile_range: Tuple[float, float] = (0.5, 12.0)
	obs_soft_clip_gain_range: Tuple[float, float] = (1.0, 5.0)
	obs_quantization_enabled: bool = True
	obs_quantization_prob: float = 0.30
	obs_quant_mode: str = "random"
	obs_quant_levels_range: Tuple[int, int] = (8, 300)
	obs_quant_dead_zone_width_range: Tuple[float, float] = (0.01, 0.15)
	obs_wrap_enabled: bool = False
	obs_wrap_prob: float = 0.0
	obs_wrap_bits_range: Tuple[int, int] = (8, 16)
	obs_wrap_signed_prob: float = 0.3
	obs_censoring_enabled: bool = False
	obs_censoring_prob: float = 0.0
	obs_censor_mode: str = "random"
	obs_censor_percentile_range: Tuple[float, float] = (2.0, 18.0)

	# Phase 4 — Transmission/storage
	obs_stuck_enabled: bool = True
	obs_stuck_prob: float = 0.18
	obs_stuck_n_segments_range: Tuple[int, int] = (1, 4)
	obs_stuck_duration_range: Tuple[int, int] = (5, 200)
	obs_stuck_mode: str = "random"
	obs_stuck_mode_weights: Dict[str, float] = field(default_factory=_default_stuck_mode_weights)
	obs_stuck_sentinel_values: List[float] = field(default_factory=lambda: [-9999.0, -1.0, 0.0, 99999.0, 65535.0])
	obs_dropout_enabled: bool = False
	obs_dropout_prob: float = 0.0
	obs_dropout_mode: str = "random"
	obs_dropout_mode_weights: Dict[str, float] = field(default_factory=_default_dropout_mode_weights)
	obs_dropout_burst_rate: float = 0.005
	obs_dropout_burst_len_range: Tuple[int, int] = (1, 20)
	obs_dropout_periodic_enabled: bool = False
	obs_dropout_periodic_prob: float = 0.0
	obs_dropout_periodic_period_range: Tuple[int, int] = (5, 50)
	obs_dropout_periodic_duration_range: Tuple[int, int] = (1, 5)
	obs_duplicate_enabled: bool = False
	obs_duplicate_prob: float = 0.0
	obs_duplicate_rate: float = 0.005
	obs_duplicate_count_range: Tuple[int, int] = (2, 4)
	obs_jitter_enabled: bool = False
	obs_jitter_prob: float = 0.0
	obs_jitter_mode: str = "random"
	obs_jitter_std_steps: float = 0.5
	obs_jitter_linear_drift_rate_range: Tuple[float, float] = (-0.005, 0.005)
	obs_polarity_enabled: bool = False
	obs_polarity_prob: float = 0.0
	obs_polarity_error_rate: float = 0.002
	obs_polarity_burst_len_range: Tuple[int, int] = (1, 8)

	# Phase 5 — Post-processing
	obs_aggregation_enabled: bool = False
	obs_aggregation_prob: float = 0.0
	obs_agg_fraction_range: Tuple[float, float] = (0.15, 0.50)
	obs_agg_window_range: Tuple[int, int] = (3, 30)
	obs_smoothing_enabled: bool = False
	obs_smoothing_prob: float = 0.0
	obs_smooth_window_range: Tuple[int, int] = (3, 25)
	obs_rounding_enabled: bool = False
	obs_rounding_prob: float = 0.0
	obs_rounding_factors: List[float] = field(default_factory=lambda: [1, 2, 5, 10, 25, 50, 100, 500, 1000])
	obs_resolution_change_enabled: bool = False
	obs_resolution_change_prob: float = 0.0
	obs_resolution_coarse_levels_range: Tuple[int, int] = (8, 50)
	obs_resolution_fine_levels_range: Tuple[int, int] = (80, 500)
	obs_calibration_enabled: bool = False
	obs_calibration_prob: float = 0.0
	obs_cal_interval_range: Tuple[int, int] = (100, 1000)
	obs_cal_pattern_len_range: Tuple[int, int] = (3, 10)
	obs_cal_magnitude_range: Tuple[float, float] = (1.0, 5.0)
	obs_permanent_shift_enabled: bool = False
	obs_permanent_shift_prob: float = 0.0
	obs_permanent_shift_n_range: Tuple[int, int] = (1, 2)
	obs_permanent_shift_mode: str = "random"
	obs_permanent_shift_magnitude_range: Tuple[float, float] = (1.0, 5.0)

	# ---- Structural validation before observation corruption ----
	pre_observation_validation_enabled: bool = True
	preobs_near_constant_rtol: float = 1e-10
	preobs_near_constant_atol: float = 1e-12

	# ---- Final numerical Validation ----
	validation_enabled: bool = True
	max_retries: int = 10
	val_nan_fraction_max: float = 0.5
	val_near_constant_enabled: bool = True
	val_near_constant_rtol: float = 1e-10
	val_near_constant_atol: float = 1e-12
	val_max_abs: float = 1e9
	val_std_max: float = 1e7
	val_max_to_std_ratio_max: float = 1e6

	# ---- High-dynamic-range detection ----
	# If the post-scale signal's dynamic range exceeds this threshold, the
	# SignalProperties.high_dynamic_range flag is set so the observation
	# layer uses log quantization and skips hard percentile clipping.
	hdr_detection_enabled: bool = True
	hdr_ratio_threshold: float = 1e4

	def __post_init__(self):
		"""Lightweight config sanity checks.

        Emits warnings (not errors) so existing configs keep working. Catches:
          - changepoint_max low enough that rate knob is dead
          - scale range with negative/zero width
          - count-incompatible scale range when intermittency_mode is a
            count mode
        """
		import warnings
		if self.canonical_process_type not in {
			"none", "periodic_pulse", "cumulative_counter", "bounded_stock",
			"threshold_hysteresis", "refractory_renewal",
		}:
			raise ValueError(f"Unknown canonical_process_type={self.canonical_process_type!r}")
		if self.canonical_process_type != "none":
			if set(self.canonical_visible_cycle_band_weights) != set(self.canonical_visible_cycle_ranges):
				raise ValueError("Canonical visible-cycle bands need matching weights and ranges")
			if min(self.canonical_visible_cycle_band_weights.values()) < 0 or sum(self.canonical_visible_cycle_band_weights.values()) <= 0:
				raise ValueError("Canonical visible-cycle weights must be nonnegative with positive sum")
			if any(lo <= 0 or hi < lo for lo, hi in self.canonical_visible_cycle_ranges.values()):
				raise ValueError("Canonical visible-cycle ranges must be positive and ordered")
			lo, hi = self.canonical_pulse_width_fraction_range
			if not 0 < lo <= hi < 0.5:
				raise ValueError("Canonical pulse width fractions must be ordered within (0, 0.5)")
			lo, hi = self.canonical_events_per_context_range
			if not 1 <= int(lo) <= int(hi):
				raise ValueError("Canonical events per context must be positive and ordered")
		if self.calibration_reference not in {"context", "full_series"}:
			raise ValueError("calibration_reference must be 'context' or 'full_series'")
		if self.observation_profile_mode not in {"legacy", "random", "fixed"}:
			raise ValueError("observation_profile_mode must be legacy | random | fixed")
		if self.observation_profile_mode == "fixed" and (
				self.observation_profile_fixed not in self.observation_profiles):
			raise ValueError(
				f"Unknown observation_profile_fixed={self.observation_profile_fixed!r}"
			)
		unknown_profiles = set(self.observation_profile_weights) - set(self.observation_profiles)
		if unknown_profiles:
			raise ValueError(f"Observation profile weights reference unknown profiles: {sorted(unknown_profiles)}")
		if self.obs_structural_zero_policy not in {"exact", "measured", "censored"}:
			raise ValueError("obs_structural_zero_policy must be exact | measured | censored")

		T_guess = (self.C + self.H +
				   (self.stride if self.stride is not None else self.H // 2)
				   * (self.N_samples - 1))
		expected_cp = self.changepoint_rate_per_1000 * T_guess / 1000.0
		if (self.changepoint_max is not None
				and self.changepoint_max < 0.7 * expected_cp
				and self.changepoint_enabled):
			warnings.warn(
				f"changepoint_max={self.changepoint_max} < "
				f"0.7 * E[Poisson]={expected_cp:.1f} under T={T_guess}; "
				f"changepoint_rate_per_1000 is effectively dead.",
				RuntimeWarning,
			)
		lo, hi = self.scale_log_range
		if hi < lo:
			raise ValueError(
				f"scale_log_range upper ({hi}) < lower ({lo})"
			)
		if (self.intermittency_enabled
				and self.intermittency_mode in (
						"discrete_counts", "zip", "zinb", "croston",
						"hawkes_continuous", "self_correcting",
				)
				and (hi - lo) > 1.5
				and self.scale_offset_prob > 0.2):
			warnings.warn(
				f"intermittency_mode={self.intermittency_mode} with "
				f"scale_log_range=({lo},{hi}): semantic-safe affine will "
				f"restrict to identity/unit for count branches, so the "
				f"wide scale range has no effect here.",
				RuntimeWarning,
			)

		def _check_prob(name: str, value: float) -> None:
			if not (0.0 <= float(value) <= 1.0):
				raise ValueError(f"{name} must be in [0, 1], got {value}")

		def _check_range(name: str, pair: Tuple[float, float]) -> None:
			if len(pair) != 2 or float(pair[1]) < float(pair[0]):
				raise ValueError(f"{name} must be an ordered (lo, hi) range, got {pair}")

		def _check_weights(name: str, weights: Dict[Any, float], allowed=None) -> None:
			if not weights:
				raise ValueError(f"{name} must be non-empty")
			if allowed is not None:
				bad = set(weights) - set(allowed)
				if bad:
					raise ValueError(f"{name} contains unknown keys: {sorted(bad)}")
			vals = [float(v) for v in weights.values()]
			if any(v < 0.0 for v in vals) or sum(vals) <= 0.0:
				raise ValueError(f"{name} must have non-negative weights with positive sum")

		if self.seasonal_component_count_weights is not None:
			_check_weights(
				"seasonal_component_count_weights",
				self.seasonal_component_count_weights,
				{0, 1, 2, 3, 4, 5, 6},
			)
		if self.calendar_requires_seasonal_carrier:
			count_weights = self.seasonal_component_count_weights
			has_positive_count = (
				any(int(n) > 0 and float(w) > 0 for n, w in count_weights.items())
				if count_weights else int(self.n_seasonal_range[1]) >= 1
			)
			if not self.seasonality_enabled or not has_positive_count:
				raise ValueError(
					"A calendar without additive application requires a nonzero seasonal carrier: "
					"enable seasonality with positive count support, or allow additive application."
				)
		_check_weights(
			"seasonal_period_source_weights",
			self.seasonal_period_source_weights,
			{"absolute_steps", "visible_cycles", "near_context"},
		)
		_check_weights(
			"seasonal_visible_cycle_band_weights",
			self.seasonal_visible_cycle_band_weights,
			self.seasonal_visible_cycle_ranges.keys(),
		)
		_check_range("seasonal_absolute_period_range", self.seasonal_absolute_period_range)
		_check_range(
			"seasonal_near_context_visible_cycles_range",
			self.seasonal_near_context_visible_cycles_range,
		)
		for key, pair in self.seasonal_visible_cycle_ranges.items():
			_check_range(f"seasonal_visible_cycle_ranges[{key!r}]", pair)
			if float(pair[0]) <= 0.0:
				raise ValueError("seasonal visible-cycle ranges must be positive")
		_check_prob("seasonal_harmonic_attach_prob", self.seasonal_harmonic_attach_prob)
		if int(self.seasonal_harmonic_order_range[0]) < 2:
			raise ValueError("seasonal_harmonic_order_range must start at >= 2")
		intermittency_names = {m.value for m in IntermittencyMode if m != IntermittencyMode.NONE}
		_check_weights(
			"intermittency_mode_weights",
			self.intermittency_mode_weights,
			intermittency_names,
		)
		if float(self.ar_innovation_std_floor) < 0.0:
			raise ValueError("ar_innovation_std_floor must be >= 0")
		if float(self.lrd_signal_std_floor) < 0.0:
			raise ValueError("lrd_signal_std_floor must be >= 0")

		method_names = {"linear", "pchip", "piecewise_constant"}
		if self.schedule_motif_shape_method != "random" and self.schedule_motif_shape_method not in method_names:
			raise ValueError(
				f"schedule_motif_shape_method must be 'random' or one of {sorted(method_names)}"
			)
		_check_weights("schedule_motif_shape_method_weights", self.schedule_motif_shape_method_weights, method_names)
		_check_weights("schedule_calendar_archetype_weights", self.schedule_calendar_archetype_weights, _CALENDAR_ARCHETYPES.keys())
		_check_weights("schedule_mixer_gate_mode_weights", self.schedule_mixer_gate_mode_weights, {"periodic", "soft", "cycle_snapped"})
		_check_weights("schedule_coupling_source_weights", self.schedule_coupling_source_weights, {"latent_basis", "seasonal"})
		_check_weights("schedule_gate_duty_mode_weights", self.schedule_gate_duty_mode_weights, self.schedule_gate_duty_ranges.keys())
		_check_weights("schedule_gate_visible_cycle_mode_weights", self.schedule_gate_visible_cycle_mode_weights, self.schedule_gate_visible_cycle_ranges.keys())
		_check_weights("intermittency_periodic_duty_mode_weights", self.intermittency_periodic_duty_mode_weights, self.intermittency_periodic_duty_ranges.keys())
		_check_weights("intermittency_periodic_visible_cycle_mode_weights", self.intermittency_periodic_visible_cycle_mode_weights, self.intermittency_periodic_visible_cycle_ranges.keys())
		_check_weights("schedule_motif_shape_spike_kernel_weights", self.schedule_motif_shape_spike_kernel_weights,
					   {"box", "triangle", "half_sine", "gaussian", "exp_decay", "double_exp", "saw"})
		for name in (
				"schedule_calendar_motif_prob", "schedule_calendar_slot_width_jitter_prob",
				"schedule_event_forecast_overlap_prob",
				"intermittency_periodic_gate_prob",
				"intermittency_periodic_exact_zero_prob",
				"schedule_motif_shape_spike_prob", "schedule_motif_shape_spike_extreme_prob",
				"schedule_motif_shape_spike_negative_prob",
				"schedule_zero_symbol_prob", "schedule_zero_symbol_max_frac",
		):
			_check_prob(name, getattr(self, name))
		if int(self.schedule_zero_symbol_min_slots) < 1:
			raise ValueError("schedule_zero_symbol_min_slots must be >= 1")
		if int(self.schedule_piecewise_min_block_samples) < 1:
			raise ValueError("schedule_piecewise_min_block_samples must be >= 1")
		if int(self.schedule_event_min_width_samples) < 1:
			raise ValueError("schedule_event_min_width_samples must be >= 1")
		if int(self.schedule_slot_min_samples_per_slot) < 1:
			raise ValueError("schedule_slot_min_samples_per_slot must be >= 1")
		if int(self.schedule_motif_min_samples_per_slot) < 1:
			raise ValueError("schedule_motif_min_samples_per_slot must be >= 1")
		if float(self.schedule_structural_period_max_grid_snap_rel) < 0.0:
			raise ValueError("schedule_structural_period_max_grid_snap_rel must be >= 0")
		if int(self.schedule_effect_max_retries) < 1:
			raise ValueError("schedule_effect_max_retries must be >= 1")
		if float(self.schedule_effect_near_constant_rtol) < 0.0:
			raise ValueError("schedule_effect_near_constant_rtol must be >= 0")
		if float(self.schedule_effect_near_constant_atol) < 0.0:
			raise ValueError("schedule_effect_near_constant_atol must be >= 0")
		if self.schedule_zero_transition not in {"hard", "mixed"}:
			raise ValueError("schedule_zero_transition must be 'hard' or 'mixed'")
		for name, ranges in (
				("schedule_gate_duty_ranges", self.schedule_gate_duty_ranges),
				("intermittency_periodic_duty_ranges", self.intermittency_periodic_duty_ranges),
		):
			for key, pair in ranges.items():
				_check_range(f"{name}[{key!r}]", pair)
				if float(pair[0]) < 0.0 or float(pair[1]) > 1.0:
					raise ValueError(f"{name}[{key!r}] must stay inside [0, 1]")
		for key, pair in self.intermittency_periodic_visible_cycle_ranges.items():
			_check_range(f"intermittency_periodic_visible_cycle_ranges[{key!r}]", pair)
			if float(pair[0]) <= 0.0:
				raise ValueError("intermittency_periodic_visible_cycle_ranges must be positive")
		for name in (
				"schedule_gate_edge_softness_range", "intermittency_periodic_edge_softness_range",
				"schedule_motif_shape_spike_amplitude_log_range",
				"schedule_motif_shape_spike_extreme_range",
				"schedule_motif_shape_spike_width_range",
		):
			_check_range(name, getattr(self, name))
		lo_i, hi_i = self.intermittency_periodic_period_range
		if int(lo_i) < 2 or int(hi_i) < int(lo_i):
			raise ValueError("intermittency_periodic_period_range must be ordered integers with lo >= 2")
		if self.intermittency_periodic_period_mode not in {"context_visible_cycles", "absolute_steps"}:
			raise ValueError("intermittency_periodic_period_mode must be context_visible_cycles or absolute_steps")
		if self.intermittency_periodic_visible_cycle_sampling not in {"log_uniform", "uniform"}:
			raise ValueError("intermittency_periodic_visible_cycle_sampling must be log_uniform or uniform")
		if int(self.intermittency_periodic_min_period) < 2:
			raise ValueError("intermittency_periodic_min_period must be >= 2")
		if not (0.0 < float(self.intermittency_periodic_max_period_frac_of_context) <= 2.0):
			raise ValueError("intermittency_periodic_max_period_frac_of_context must be in (0, 2]")
		lo_g, hi_g = self.schedule_gate_period_range
		if int(lo_g) < 2 or int(hi_g) < int(lo_g):
			raise ValueError("schedule_gate_period_range must be ordered integers with lo >= 2")
		if self.schedule_gate_period_mode not in {"context_visible_cycles", "absolute_steps"}:
			raise ValueError("schedule_gate_period_mode must be context_visible_cycles or absolute_steps")
		if self.schedule_gate_visible_cycle_sampling not in {"log_uniform", "uniform"}:
			raise ValueError("schedule_gate_visible_cycle_sampling must be log_uniform or uniform")
		if int(self.schedule_gate_min_period) < 2:
			raise ValueError("schedule_gate_min_period must be >= 2")
		if float(self.schedule_commensurate_max_joint_period_frac_of_context) <= 0.0:
			raise ValueError("schedule_commensurate_max_joint_period_frac_of_context must be > 0")
		if not (0.0 < float(self.schedule_gate_max_period_frac_of_context) <= 2.0):
			raise ValueError("schedule_gate_max_period_frac_of_context must be in (0, 2]")
		if self.schedule_gate_fixed_period is not None and float(self.schedule_gate_fixed_period) < 2.0:
			raise ValueError("schedule_gate_fixed_period must be >= 2 when set")
		if self.schedule_gate_fixed_duty_cycle is not None:
			_check_prob("schedule_gate_fixed_duty_cycle", float(self.schedule_gate_fixed_duty_cycle))
		if self.schedule_slot_active_frac_range is not None:
			_check_range("schedule_slot_active_frac_range", self.schedule_slot_active_frac_range)
			if float(self.schedule_slot_active_frac_range[0]) <= 0.0 or float(self.schedule_slot_active_frac_range[1]) > 1.0:
				raise ValueError("schedule_slot_active_frac_range must be inside (0, 1]")
		for key, pair in self.schedule_gate_visible_cycle_ranges.items():
			_check_range(f"schedule_gate_visible_cycle_ranges[{key!r}]", pair)
			if float(pair[0]) <= 0.0:
				raise ValueError("schedule_gate_visible_cycle_ranges must be positive")
		_check_range("schedule_event_forecast_overlap_region", self.schedule_event_forecast_overlap_region)
		if not self.schedule_calendar_slot_width_values or any(int(v) <= 0 for v in self.schedule_calendar_slot_width_values):
			raise ValueError("schedule_calendar_slot_width_values must contain positive integers")
		if self.obs_noise_power_reference not in {"context", "full_series"}:
			raise ValueError("obs_noise_power_reference must be 'context' or 'full_series'")

	@property
	def calendar_requires_seasonal_carrier(self) -> bool:
		# Calendar application precedes trend, noise and other additive modules.
		# The deprecated clock switch does not provide an alternative carrier.
		return (self.latent_calendar_enabled
				and float(self.schedule_mode_weights.get("additive", 0.0)) <= 0.0)

	@property
	def effective_stride(self) -> int:
		return self.stride if self.stride is not None else self.H // 2

	@property
	def total_length(self) -> int:
		return self.C + self.H + self.effective_stride * (self.N_samples - 1)


# ============================================================
# Helper: weighted random choice from dict
# ============================================================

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


# ============================================================
# Helper: inclusive integer draw
# ============================================================

def _inclusive_int(rng: np.random.Generator, lohi: Tuple[int, int]) -> int:
	"""Draw an integer from the INCLUSIVE range [lo, hi].

    Replaces the widespread `_inclusive_int(rng, some_n_range)` idiom which is
    upper-exclusive and therefore subtly wrong almost everywhere it's used.
    """
	lo, hi = int(lohi[0]), int(lohi[1])
	if hi < lo:
		raise ValueError(f"inclusive range requires hi >= lo, got ({lo}, {hi})")
	return int(rng.integers(lo, hi + 1))


# ============================================================
# 5. SEASONALITY — PeriodicLayer + ClockLayer + LatentCalendarLayer
#
# Responsibility split:
#   PeriodicLayer        – smooth multi-period shapes, always additive
#   ClockLayer           – smooth band-specific shapes, additive or multiplicative
#   LatentCalendarLayer – blocky/binary/event patterns (post-FM, owns all
#                            phase-local and motif-style structures)
# ============================================================

# ── 5a. PeriodicLayer ──

class PeriodicLayer:
	"""
    Multi-period seasonality engine.

    Samples period lengths log-uniformly over [2, T] with a soft visibility
    prior, renders each as a bridged atomic shape, and composes them with
    configurable amplitude weighting and optional cross-scale modulation.
    Frequency-agnostic: identical behaviour for all freq values.
    """

	def __call__(
			self, T: int, C: int, config: GeneratorConfig,
			rng: np.random.Generator,
	) -> Tuple[np.ndarray, List[np.ndarray], dict]:
		"""
        Returns (composite_signal, [component_arrays], metadata).
        """
		chosen, vis_classes = self._select_periods(T, C, config, rng)
		meta = self._empty_meta()
		meta["cross_scale_applied"] = False

		if len(chosen) == 0:
			return np.zeros(T), [], meta

		weights, wt_mode = self._compute_weights(
			chosen, vis_classes, config, rng,
		)
		meta["weight_mode"] = wt_mode

		signal, components, spike_meta = self._render_components(
			T, chosen, weights, config, rng,
		)

		if (len(components) >= 2
				and rng.random() < config.seasonal_cross_scale_prob):
			signal, components = self._apply_cross_scale(
				signal, components, config, rng,
			)
			meta["cross_scale_applied"] = True

		meta["periods_used"] = [p for p, _ in chosen]
		meta["period_labels"] = [lbl for _, lbl in chosen]
		meta["independent_component_count"] = int(sum(
			not str(lbl).startswith(("harmonic:", "close_pair"))
			for _, lbl in chosen
		))
		meta["harmonic_component_count"] = int(sum(
			str(lbl).startswith("harmonic:") for _, lbl in chosen
		))
		meta["period_sources"] = [
			("harmonic" if str(lbl).startswith("harmonic:") else str(lbl).split(":")[0])
			for _, lbl in chosen
		]
		meta["period_weights"] = weights.tolist()
		meta["visibility_classes"] = list(vis_classes)

		full_p = [p for (p, _), vc in zip(chosen, vis_classes)
				  if vc == "full"]
		part_p = [p for (p, _), vc in zip(chosen, vis_classes)
				  if vc == "partial"]
		meta["dominant_full"] = max(full_p) if full_p else None
		meta["dominant_partial"] = max(part_p) if part_p else None
		meta["components"] = {
			f"comp_{i}": c for i, c in enumerate(components)
		}
		meta["spike"] = spike_meta  # None if no spike applied
		return signal, components, meta

	# ── period selection ──

	@staticmethod
	def _sample_component_count(config: GeneratorConfig, rng: np.random.Generator) -> int:
		"""Condition zero-count draws only when the downstream calendar needs energy.

		Keep the original first draw so already-compatible samples consume the
		same random numbers. A zero count cannot feed a gate/multiplicative-only
		calendar; draw from the positive conditional prior instead of spending a
		whole-row retry on an impossible combination. Relative positive weights
		are preserved. Additive calendars and non-calendar laws retain zeros.
		"""
		count_weights = config.seasonal_component_count_weights
		if count_weights:
			n_comp = int(_weighted_choice(count_weights, rng))
			if n_comp == 0 and config.calendar_requires_seasonal_carrier:
				positive = {n: w for n, w in count_weights.items() if int(n) > 0 and float(w) > 0}
				if not positive:
					raise ValueError("Calendar requires a nonzero seasonal carrier")
				n_comp = int(_weighted_choice(positive, rng))
		else:
			lo, hi = config.n_seasonal_range
			n_comp = int(rng.integers(lo, hi + 1))
			if n_comp <= 0 and config.calendar_requires_seasonal_carrier:
				if hi < 1:
					raise ValueError("Calendar requires a nonzero seasonal carrier")
				n_comp = int(rng.integers(max(1, lo), hi + 1))
		return n_comp

	def _select_periods(
			self, T: int, C: int, config: GeneratorConfig,
			rng: np.random.Generator,
	) -> Tuple[List[Tuple[float, str]], List[str]]:
		"""
        Sample seasonal periods log-uniformly over [2, T], weighted by
        visibility.  Frequency-agnostic: the same distribution is used for
        all freq values including 'generic'.

        Every sampled period P is classified post-hoc:
          full     — C/P >= min_visible_cycles  (at least 2 full cycles in context)
          partial  — P <= T but C/P < min_visible_cycles
        Partial periods are included with probability seasonal_partial_long_prob
        and their amplitude is dampened.
        """
		n_comp = self._sample_component_count(config, rng)
		if n_comp <= 0:
			return [], []

		# Independent periods come from a mixture of local absolute scales,
		# context-relative visible-cycle bands, and a small near-context tail.
		raw = self._sample_hierarchical(T, C, config, rng, n_comp)

		# Harmonics are dependent children of an already sampled base period;
		# they do not change the independent component count.
		if raw and rng.random() < float(getattr(config, "seasonal_harmonic_attach_prob", 0.0)):
			parent_idx = int(rng.integers(0, len(raw)))
			parent_period, parent_source = raw[parent_idx]
			h_lo, h_hi = getattr(config, "seasonal_harmonic_order_range", (2, 4))
			order = _inclusive_int(rng, (max(2, int(h_lo)), max(2, int(h_hi))))
			child_period = max(2.0, float(parent_period) / float(order))
			raw.append((child_period, f"harmonic:{parent_source}:{order}"))

		# Optional explicit close-period pair for beat-series exposure.  This is
		# appended before visibility classification so the pair participates in
		# the same full/partial filtering as ordinary periods.
		if (float(getattr(config, "seasonal_close_pair_prob", 0.0)) > 0.0
				and rng.random() < float(getattr(config, "seasonal_close_pair_prob", 0.0))):
			if raw:
				P1 = float(raw[int(rng.integers(0, len(raw)))][0])
			else:
				P1 = float(np.exp(rng.uniform(np.log(2.0), np.log(max(C / 2, 3.0)))))
			d_lo, d_hi = getattr(config, "seasonal_close_pair_rel_delta_range", (0.02, 0.10))
			d_lo = max(1e-4, float(d_lo))
			d_hi = max(d_lo * (1.0 + 1e-6), float(d_hi))
			delta = float(rng.uniform(d_lo, d_hi))
			sign = -1.0 if rng.random() < 0.5 else 1.0
			P2 = float(np.clip(P1 * (1.0 + sign * delta), 2.0, max(float(T), 2.0)))
			raw.append((P1, "close_pair"))
			raw.append((P2, "close_pair"))

		# Classify and optionally drop partial-visibility periods.
		chosen: List[Tuple[float, str]] = []
		vis_cls: List[str] = []

		for P, label in raw:
			nv = C / P
			if nv >= config.min_visible_cycles:
				chosen.append((P, str(label)))
				vis_cls.append("full")
			elif P <= T:
				# The near-context source is an explicit forecasting law, not an
				# accidental low-visibility draw. Other partial periods retain
				# the configured thinning probability.
				keep_partial = (
					str(label).startswith("near_context")
					or rng.random() < config.seasonal_partial_long_prob
				)
				if keep_partial:
					chosen.append((P, str(label)))
					vis_cls.append("partial")

		# Preserve the requested nonzero component count if thinning removed all
		# proposals. The shortest proposal is the most context-identifiable.
		if not chosen and raw:
			P, label = min(raw, key=lambda item: item[0])
			chosen = [(float(P), str(label))]
			vis_cls = [
				"full" if C / max(float(P), 1e-12) >= config.min_visible_cycles
				else "partial"
			]

		dedup_threshold = 0.0 if bool(getattr(config, "seasonal_close_pair_dedup_exempt", False)) else config.seasonal_log_dedup_threshold
		chosen, vis_cls = self._dedup_log(
			chosen, vis_cls, dedup_threshold,
		)
		chosen = self._apply_jitter(chosen, config, rng)

		# Jitter changes the realized period, so all metadata/invariants must be
		# recomputed from the final period rather than the pre-jitter proposal.
		chosen = [(float(np.clip(P, 2.0, float(T))), str(lbl)) for P, lbl in chosen]
		vis_cls = [
			("full" if (float(C) / max(float(P), 1e-12)) >= float(config.min_visible_cycles) else "partial")
			for P, _lbl in chosen
		]
		chosen, vis_cls = self._dedup_log(chosen, vis_cls, dedup_threshold)

		order = sorted(range(len(chosen)), key=lambda i: chosen[i][0])
		chosen = [chosen[i] for i in order]
		vis_cls = [vis_cls[i] for i in order]
		return chosen, vis_cls

	# ── helpers ──

	@staticmethod
	def _vis_weight(n_visible: float, softness: float) -> float:
		x = softness * (n_visible - 1.0)
		if x >= 0:
			return 1.0 / (1.0 + np.exp(-x))
		ex = np.exp(x)
		return ex / (1.0 + ex)

	def _sample_hierarchical(
			self, T: int, C: int, config: GeneratorConfig,
			rng: np.random.Generator, n: int,
	) -> List[Tuple[float, str]]:
		"""Sample independent periods from interpretable context-stable priors."""
		out: List[Tuple[float, str]] = []
		source_weights = getattr(config, "seasonal_period_source_weights")
		for _ in range(max(0, int(n))):
			source = str(_weighted_choice(source_weights, rng))
			if source == "absolute_steps":
				lo, hi = getattr(config, "seasonal_absolute_period_range", (4.0, 512.0))
				lo = max(2.0, float(lo))
				hi = max(lo, min(float(hi), float(T)))
				P = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
			elif source == "near_context":
				lo, hi = getattr(
					config, "seasonal_near_context_visible_cycles_range", (0.75, 1.50)
				)
				lo = max(float(lo), 1e-6)
				hi = max(float(hi), lo)
				visible_cycles = float(rng.uniform(lo, hi))
				P = float(C) / visible_cycles
			else:
				band = str(_weighted_choice(
					getattr(config, "seasonal_visible_cycle_band_weights"), rng
				))
				lo, hi = getattr(config, "seasonal_visible_cycle_ranges")[band]
				lo = max(float(lo), 1e-6)
				hi = max(float(hi), lo)
				visible_cycles = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
				P = float(C) / visible_cycles
				source = f"visible_cycles:{band}"
			out.append((float(np.clip(P, 2.0, max(float(T), 2.0))), source))
		return out

	@staticmethod
	def _dedup_log(
			chosen: List[Tuple[float, str]], vis: List[str],
			threshold: float,
	) -> Tuple[List[Tuple[float, str]], List[str]]:
		if len(chosen) <= 1:
			return chosen, vis
		order = sorted(range(len(chosen)), key=lambda i: chosen[i][0])
		rc = [chosen[order[0]]]
		rv = [vis[order[0]]]
		for j in range(1, len(order)):
			i = order[j]
			if abs(np.log(chosen[i][0]) - np.log(rc[-1][0])) > threshold:
				rc.append(chosen[i])
				rv.append(vis[i])
		return rc, rv

	def _apply_jitter(
			self, chosen: List[Tuple[float, str]],
			config: GeneratorConfig, rng: np.random.Generator,
	) -> List[Tuple[float, str]]:
		out = []
		for P, label in chosen:
			if rng.random() < config.seasonal_lognormal_jitter_prob:
				Pj = P * np.exp(rng.normal(
					0.0, config.seasonal_lognormal_jitter_sigma,
				))
			else:
				Pj = P * (1.0 + rng.uniform(
					-config.period_jitter_pct,
					config.period_jitter_pct,
				))
			out.append((max(Pj, 2.0), label))
		return out

	# ── weighting ──

	def _compute_weights(self, chosen, vis_classes, config, rng):
		n = len(chosen)
		if n == 0:
			return np.array([]), "none"

		if config.seasonal_weight_mode == "random":
			mode = _weighted_choice(config.seasonal_weight_mode_weights, rng)
		else:
			mode = config.seasonal_weight_mode

		if mode == "dirichlet":
			alpha = rng.uniform(*config.seasonal_dirichlet_alpha_range)
			w = rng.dirichlet(np.full(n, alpha))
		elif mode == "dominant_scale":
			dom_w = rng.uniform(*config.seasonal_dominant_weight_range)
			dom_idx = int(rng.integers(0, n))
			rest = (1.0 - dom_w) / max(n - 1, 1)
			w = np.full(n, rest)
			w[dom_idx] = dom_w
		else:
			decay = rng.uniform(*config.seasonal_weight_decay_range)
			w = np.array([decay ** (n - 1 - r) for r in range(n)])
			if rng.random() < config.seasonal_weight_permute_prob:
				rng.shuffle(w)

		w = w / (w.sum() + 1e-30)

		# If an explicit close-period pair was requested, keep its amplitudes
		# comparable so the beat envelope is visible instead of one component
		# dominating the other.
		close_idx = [i for i, (_p, lbl) in enumerate(chosen) if str(lbl) == "close_pair"]
		if len(close_idx) >= 2:
			i0, i1 = close_idx[0], close_idx[1]
			r_lo, r_hi = getattr(config, "seasonal_close_pair_amp_balance_range", (0.5, 2.0))
			r_lo = max(float(r_lo), 1e-6)
			r_hi = max(float(r_hi), r_lo * (1.0 + 1e-6))
			ratio = float(np.exp(rng.uniform(np.log(r_lo), np.log(r_hi))))
			pair_total = min(0.85, max(float(w[i0] + w[i1]), 0.45))
			other_idx = [i for i in range(n) if i not in (i0, i1)]
			other_sum = float(np.sum(w[other_idx])) if other_idx else 0.0
			if other_idx and other_sum > 1e-12:
				w[other_idx] = w[other_idx] / other_sum * (1.0 - pair_total)
			elif other_idx:
				w[other_idx] = (1.0 - pair_total) / len(other_idx)
			w[i0] = pair_total * ratio / (1.0 + ratio)
			w[i1] = pair_total / (1.0 + ratio)

		for i, vc in enumerate(vis_classes):
			if vc == "partial":
				w[i] *= rng.uniform(*config.seasonal_partial_long_amp_range)
		w = w / (w.sum() + 1e-30)
		return w, mode

	# ── rendering ──

	# Intermittency modes whose downstream semantics (non_negative /
	# count) make negative seasonal spikes nonsensical — force +sign.
	_COUNT_SPIKE_POSITIVE_MODES = frozenset({
		"discrete_counts", "zip", "zinb", "croston",
		"hawkes_continuous", "self_correcting",
	})

	def _plan_spike(self, chosen, config, rng):
		"""Decide per-row whether a spike overlay is applied and, if so,
        to which component. Returns spike_idx (or None) — sign is now
        sampled per-spike inside _sample_spike_overlay.

        Eligible-component selection is biased toward shorter periods via
        weights ∝ 1/log(P), concentrating spike content at the
        intraday/daily/shift bands that match the design rationale
        (morning peak, shift-change, lunch-rush). Long multi-week periods
        are still eligible but down-weighted.

        RNG consumption is gated on seasonal_spike_enabled AND
        seasonal_spike_prob>0 so leaving the feature off does not shift
        the RNG stream for existing configs.
        """
		if not (config.seasonal_spike_enabled
				and config.seasonal_spike_prob > 0.0):
			return None
		if rng.random() >= config.seasonal_spike_prob:
			return None

		min_p = config.seasonal_spike_min_period
		eligible = [
			i for i, (P_f, _) in enumerate(chosen)
			if int(round(P_f)) >= min_p
		]
		if not eligible:
			return None

		# Weight by 1/log(P) — shorter periods are preferred. Use log(P+1)
		# to avoid div-by-zero and keep weights bounded for small P.
		log_periods = np.array(
			[np.log(max(int(round(chosen[i][0])), 2) + 1.0) for i in eligible]
		)
		weights = 1.0 / log_periods
		weights = weights / weights.sum()
		spike_idx = int(rng.choice(eligible, p=weights))
		return spike_idx

	@staticmethod
	def _sample_spike_overlay(P_int, config, rng, cycle_scale=None):
		"""Build a length-P_int spike overlay to be added to a seasonal
        cycle template, using the shared _render_kernel helper.

        Kernel shape is sampled per spike from
        config.seasonal_spike_kernel_weights (default: predominantly
        Gaussian for smooth, Lipschitz-friendly bumps; small probability
        of triangle / half_sine / double_exp for shape diversity).

        Sign is sampled PER SPIKE (not per row): different spikes within
        the same cycle template can have different signs, allowing
        within-cycle peak+dip composition (e.g. morning peak + lunch dip
        on same daily cycle). Across-cycle sign stability is automatic
        because the overlay is sampled once and tiled.

        For count/point-process intermittency modes, sign is forced
        positive on every spike.

        Amplitude uses a log-uniform distribution by default (with a
        small extreme-tail branch for Black-Friday-class events). Width
        is weakly coupled to amplitude.

        Item 9: amplitude scale.
            cycle_scale=None    → backward-compatible: amplitude is
                                  multiplied by config.seasonal_B (a
                                  constant, the legacy semantics).
            cycle_scale=<float> → amplitude is in units of the realised
                                  cycle's std (or other scale measure
                                  passed in by the caller). This makes
                                  the nominal "spike is 5x" actually
                                  produce a spike that is ~5x the cycle
                                  scale, regardless of the constant
                                  seasonal_B or the per-component weight
                                  applied later.

        Placement is bridge-safe: each kernel has support ⊂ (0, P_int-1)
        and its endpoints are ≈0, so overlay[0] ≈ overlay[-1] = 0 and
        the bridge invariant cycle1[0] == cycle1[-1] is preserved.

        Returns (overlay, meta) or (None, None) if no spike could be
        placed (cycle too short for any sampled width).
        """
		if P_int < config.seasonal_spike_min_period:
			return None, None

		# Item 9: pick the amplitude unit. cycle_scale takes precedence
		# over the legacy seasonal_B path when provided.
		if cycle_scale is not None and float(cycle_scale) > 0:
			amp_unit = float(cycle_scale)
		else:
			amp_unit = float(config.seasonal_B)

		n_spikes = _inclusive_int(rng, config.seasonal_spike_n_range)
		wf_lo, wf_hi = config.seasonal_spike_width_frac_range

		force_positive = (
				config.intermittency_enabled
				and config.intermittency_mode in PeriodicLayer._COUNT_SPIKE_POSITIVE_MODES
		)

		overlay = np.zeros(P_int)
		positions: List[int] = []
		widths: List[int] = []
		amplitudes: List[float] = []
		signs: List[float] = []
		kernels: List[str] = []

		for _ in range(n_spikes):
			# Sample magnitude first so width-coupling can use it.
			magnitude = _sample_kernel_amplitude(
				rng,
				use_log=config.seasonal_spike_use_log_amplitude,
				log_range=config.seasonal_spike_amplitude_log_range,
				extreme_prob=config.seasonal_spike_extreme_prob,
				extreme_range=config.seasonal_spike_extreme_range,
				legacy_range=config.seasonal_spike_amplitude_range,
			)

			w_frac_base = rng.uniform(wf_lo, wf_hi)
			w_frac = _apply_width_amp_coupling(
				w_frac_base, magnitude,
				config.seasonal_spike_width_amp_coupling,
			)
			# Half-width in absolute steps. Full support = 2*half+1 samples.
			half = max(1, int(round(w_frac * P_int / 2.0)))
			# Bridge-safe center range: keep full support strictly inside
			# the open interval (0, P_int-1).
			lo_c, hi_c = half + 1, P_int - 2 - half
			if hi_c < lo_c:
				continue  # width too large for this cycle
			center = int(rng.integers(lo_c, hi_c + 1))

			# Per-spike sign: count modes force positive; otherwise sample
			# sign independently for each spike.
			if (not force_positive
					and rng.random() < config.seasonal_spike_negative_prob):
				sign_i = -1.0
			else:
				sign_i = 1.0

			amplitude = magnitude * amp_unit * sign_i

			# Sample kernel waveform; Gaussian-dominant by default.
			waveform = _weighted_choice(
				config.seasonal_spike_kernel_weights, rng
			)
			K_int = 2 * half + 1
			kernel = _render_kernel(waveform, K_int, amplitude)
			overlay[center - half: center + half + 1] += kernel

			positions.append(int(center))
			widths.append(int(K_int))
			amplitudes.append(float(amplitude))
			signs.append(float(sign_i))
			kernels.append(str(waveform))

		if not positions:
			return None, None

		meta = {
			"positions": positions,
			"widths": widths,
			"amplitudes": amplitudes,
			"signs": signs,
			"kernels": kernels,
			"amp_unit": float(amp_unit),
		}
		return overlay, meta

	def _render_components(self, T, chosen, weights, config, rng):
		signal = np.zeros(T)
		components = []

		# ── Per-row spike plan (which component) ──
		# Sign is now sampled per-spike inside _sample_spike_overlay.
		spike_idx = self._plan_spike(chosen, config, rng)
		spike_meta = None

		for rank, (P_float, _label) in enumerate(chosen):
			# Bridged two-sample atomic cycles are necessarily constant (x[0] == x[1]).
			# Keep continuous/fractional P semantics, but render every smooth seasonal
			# primitive on at least three support samples.
			P_int = max(int(round(P_float)), 3)
			K = _auto_K(P_int) if config.seasonal_K_auto else config.seasonal_K
			K = min(K, P_int)
			L = _auto_L(config.seasonal_L_base, P_int)

			if config.seasonal_method == "random":
				method = ("linear"
						  if (P_int < 15 and rng.random() < 0.6)
						  else "pchip")
			else:
				method = config.seasonal_method

			cycle1 = generate_atomic_shape(
				T=P_int, K=K, B=config.seasonal_B, L=L,
				bridge=True, method=method, rng=rng,
			)
			evolving = (config.evolving_seasonal_enabled
						and rng.random() < config.evolving_seasonal_prob)
			cycle2 = cycle3 = None
			alpha = w1 = w2 = w3 = None
			use_three = False
			if evolving:
				cycle2 = generate_atomic_shape(
					T=P_int, K=K, B=config.seasonal_B, L=L,
					bridge=True, method=method, rng=rng,
				)
				use_three = rng.random() < config.evolving_seasonal_three_cycle_prob
				if use_three:
					cycle3 = generate_atomic_shape(
						T=P_int, K=K, B=config.seasonal_B, L=L,
						bridge=True, method=method, rng=rng,
					)

				# Forward seasonal-mixture state; its prefix is independent of H.
				aL_lo, aL_hi = config.evolving_seasonal_alpha_L_range
				alpha_L = float(np.exp(rng.uniform(np.log(aL_lo), np.log(aL_hi))))

				alpha_raw = _causal_bounded_state(T, rng, alpha_L)
				alpha = (alpha_raw + 1.0) / 2.0  # [0, 1]

				if use_three:
					beta_raw = _causal_bounded_state(T, rng, alpha_L)
					beta = (beta_raw + 1.0) / 2.0
					# Three-way convex combination
					w1 = 1.0 - alpha
					w2 = alpha * (1.0 - beta)
					w3 = alpha * beta

			# ── Spike overlay (item 8): applied to cycle1 ONLY.
			# When the row is in evolving-seasonal mode, the underlying
			# seasonal cycle is rendered as α(t)·cycle1 + (1-α(t))·cycle2
			# (or a 3-way convex combination). Adding the overlay only to
			# cycle1 means the spike is faded in/out by the same α(t)
			# envelope that controls the underlying cycle evolution —
			# i.e. on phases of the row when one latent cycle shape dominates,
			# the recurring event is present; when another latent shape
			# dominates, it fades out. This is kept as a generic phase-local
			# event mechanism and should not be interpreted as date semantics.
			# It avoids introducing a separate spike-amplitude noise source
			# (which would double-count cycle-to-cycle variation already
			# provided by AMModule, AR/GARCH, and observation noise).
			if rank == spike_idx:
				# Item 9: spike amplitude is in units of the realised
				# cycle's std, not in units of the constant seasonal_B.
				# This makes "amplitude 5" mean "5x the actual cycle
				# scale" in every row, regardless of seasonal_B or the
				# per-component weight applied later. The fallback to
				# seasonal_B (when std is degenerate) preserves backward
				# behaviour for near-constant cycles.
				c_std = float(np.std(cycle1))
				if not np.isfinite(c_std) or c_std < 1e-6:
					c_std = float(config.seasonal_B)
				overlay, s_meta = self._sample_spike_overlay(
					P_int, config, rng, cycle_scale=c_std,
				)
				if overlay is not None:
					cycle1 = cycle1 + overlay
					spike_meta = {
						"component_rank": int(rank),
						"period": int(P_int),
						"evolving": bool(evolving),
						"three_cycle": bool(use_three),
						"applied_to": "cycle1_only",
						"cycle_scale": float(c_std),
						**s_meta,
					}

			if config.phase_accumulation_enabled and P_int > 2:
				phase_inc = 2.0 * np.pi / P_float
				phase = np.cumsum(np.full(T, phase_inc))
				phase_idx = ((phase % (2.0 * np.pi))
							 / (2.0 * np.pi) * P_int)
				xp = np.arange(P_int + 1, dtype=float)
				ext = np.concatenate([cycle1, cycle1[:1]])
				tiled = np.interp(phase_idx, xp, ext)
				if evolving:
					ext2 = np.concatenate([cycle2, cycle2[:1]])
					tiled2 = np.interp(phase_idx, xp, ext2)
					if use_three:
						ext3 = np.concatenate([cycle3, cycle3[:1]])
						tiled3 = np.interp(phase_idx, xp, ext3)
						tiled = w1 * tiled + w2 * tiled2 + w3 * tiled3
					else:
						tiled = (1.0 - alpha) * tiled + alpha * tiled2
			else:
				n_tiles = int(np.ceil(T / P_int))
				tiled = np.tile(cycle1, n_tiles)[:T]
				if evolving:
					tiled2 = np.tile(cycle2, n_tiles)[:T]
					if use_three:
						tiled3 = np.tile(cycle3, n_tiles)[:T]
						tiled = w1 * tiled + w2 * tiled2 + w3 * tiled3
					else:
						tiled = ((1.0 - alpha) * tiled
								 + alpha * tiled2)

			comp = weights[rank] * tiled
			components.append(comp)
			signal += comp
		return signal, components, spike_meta

	# ── cross-scale ──

	def _apply_cross_scale(self, signal, components, config, rng):
		n = len(components)
		slow_idx = int(rng.integers(max(n // 2, 1), n))
		fast_idx = int(rng.integers(0, max(n // 2, 1)))
		if slow_idx == fast_idx:
			return signal, components
		depth = rng.uniform(*config.seasonal_cross_scale_depth_range)
		slow_n = (components[slow_idx]
				  / (np.std(components[slow_idx]) + 1e-12))
		mod = 1.0 + depth * slow_n
		signal -= components[fast_idx]
		components[fast_idx] = components[fast_idx] * mod
		signal += components[fast_idx]
		return signal, components

	@staticmethod
	def _empty_meta():
		return {
			"periods_used": [], "period_labels": [], "period_sources": [],
			"independent_component_count": 0, "harmonic_component_count": 0,
			"period_weights": [], "visibility_classes": [],
			"dominant_full": None, "dominant_partial": None,
			"weight_mode": "none", "components": {},
			"spike": None,
		}


# ── 5b. ClockLayer (REMOVED) ──
#
# ClockLayer used to add an additional banded log-uniform recurrence layer
# on top of PeriodicLayer. Under the no-covariate univariate-FM regime,
# its banded period prior fully overlaps PeriodicLayer's realised support,
# and its multiplicative branch is covered by PeriodicLayer._apply_cross_scale
# plus LatentCalendarLayer's multiplicative mode. The period budget has
# been absorbed into PeriodicLayer via a wider n_seasonal_range.
#
# config.clock_enabled and config.clock_* parameters are preserved as
# deprecated no-ops for backward-compatible config loading; they have
# no effect on the generated signal.


# ── 5c. SeasonalityModule (thin composer) ──

class SeasonalityModule:
	"""
    Composer: delegates to PeriodicLayer (pre-FM).

    The previous ClockLayer dispatch has been removed: under the no-covariate
    univariate-FM regime, ClockLayer's banded period prior fully overlapped
    PeriodicLayer's realised period support, and its multiplicative branch is
    covered by PeriodicLayer._apply_cross_scale + LatentCalendarLayer's
    multiplicative mode. The period budget is absorbed by PeriodicLayer
    via a wider n_seasonal_range.

    config.clock_enabled is preserved as a deprecated no-op flag for
    backward-compatible config loading.

    Returns (signal, metadata) with full decomposition.
    """

	def __init__(self):
		self._periodic = PeriodicLayer()

	def __call__(
			self, T: int, C: int, config: GeneratorConfig,
			rng: np.random.Generator,
	) -> Tuple[np.ndarray, dict]:
		periodic_signal, _components, periodic_meta = (
			self._periodic(T, C, config, rng)
		)
		meta = dict(periodic_meta)
		return periodic_signal, meta


# ── 5d. Latent phase grammar layer ──
#
# LatentCalendarLayer: latent bases mixed by periodic/soft/cycle-snapped gates.
#
# Abstraction: reusable latent phase symbols and templates.
#
#   phase_t = ((t + phase_offset) / period) % 1.0
#   effect_t = render(template, phase_t)
#
# Bases are mixed by a convex gate, then applied additively, multiplicatively, or as a gate — no real dates needed.
# -----------------------------------------------------------------

# ── Template specs ──

@dataclass
class EventSpec:
	"""
    A single repeated event inside a cycle.

    center    : phase in [0, 1) where the kernel is centred
    amplitude : signed peak amplitude
    width     : kernel half-width as fraction of cycle [0, 1)
    waveform  : 'box' | 'triangle' | 'half_sine' | 'gaussian' |
                'exp_decay' | 'double_exp' | 'saw'
    mix       : optional dict {waveform_name: weight} for blended kernels.
                When set, `waveform` is ignored and a weighted sum is used.
    """
	center: float
	amplitude: float
	width: float
	waveform: str = "box"
	mix: Optional[Dict[str, float]] = None
	width_steps: Optional[int] = None


@dataclass
class SlotTemplate:
	"""
    Piecewise-constant template over a cycle split into equal-width slots,
    with structural typing (item 15).

    Two slots that share a type have the SAME level — that is the inductive
    bias the model uses to learn reusable latent phase symbols rather than
    fitting N IID magnitudes.

    symbols : list of int, one per equal-width slot. symbols[i] is the
              type id of slot i.
    levels  : list of float, one per type. The level of slot i is
              levels[symbols[i]].
    layout  : name of the sampled assignment grammar (metadata).

    For backward compatibility, the legacy `values` accessor returns the
    realised level per slot (i.e. [levels[s] for s in symbols]) so old
    callers keep working without modification.
    """
	symbols: List[int]
	levels: List[float]
	layout: str = "unknown"
	# Integer samples per equal-width slot when generated by LatentCalendarLayer.
	# None is retained for backward-compatible direct construction.
	slot_width: Optional[int] = None
	requested_active_frac: Optional[float] = None
	realized_active_frac: Optional[float] = None

	@property
	def values(self) -> List[float]:
		return [float(self.levels[s]) for s in self.symbols]


@dataclass
class PiecewiseTemplate:
	"""
    Piecewise-constant template with unequal block widths and structural
    typing (item 16).

    symbols : type id per block (length = n_blocks).
    levels  : per-type level (length = n_types). Block i's level is
              levels[symbols[i]].
    widths  : list of relative widths per block (need not sum to 1;
              normalised internally). Width is positional (sampled IID),
              level is structural (shared within type).
    layout  : name of the sampled assignment grammar (metadata).
    """
	symbols: List[int]
	levels: List[float]
	widths: Optional[List[float]] = None
	# Preferred structural representation. When present, these are positive
	# integer sample counts that sum exactly to the integer basis period.
	block_lengths: Optional[List[int]] = None
	layout: str = "unknown"

	@property
	def block_levels(self) -> List[float]:
		return [float(self.levels[s]) for s in self.symbols]


@dataclass
class CanonicalWaveTemplate:
	"""
    Explicit canonical periodic waveform over one latent cycle.

    This is deliberately simpler than MotifSlotTemplate: it gives the model a
    small number of clean geometric recurrence primitives without turning the
    full synthetic distribution into toy waves.  Square waves support variable
    duty cycle; triangle, sawtooth, and sine ignore duty.
    """
	waveform: str
	amplitude: float = 1.0
	bias: float = 0.0
	duty: float = 0.5


@dataclass
class LatentCalendarBasis:
	"""
    One repeating schedule component.

    period       : cycle length in *steps*
    phase_offset : shift (in steps) applied before phase computation
    strength     : scalar multiplier applied to the rendered latent basis
    template     : SlotTemplate | PiecewiseTemplate | EventMixTemplate | MotifSlotTemplate | CanonicalWaveTemplate
    """
	period: float
	template: Union[SlotTemplate, PiecewiseTemplate, "EventMixTemplate", "MotifSlotTemplate", CanonicalWaveTemplate]
	phase_offset: float = 0.0
	strength: float = 1.0


@dataclass
class EventTypeSpec:
	"""
    Reusable per-type event parameters (item 17).

    All event occurrences of the same type share these parameters
    EXACTLY — that is the inductive signal that lets a no-covariate FM
    learn "two morning shifts at 8am and 9am" as two instances of one
    type rather than two independent kernels.

    amplitude : signed peak amplitude
    width     : kernel half-width as fraction of cycle [0, 1)
    waveform  : single waveform name (used when mix is None)
    mix       : optional dict {waveform_name: weight}; if set, `waveform`
                is ignored and a weighted sum is used.
    """
	amplitude: float
	width: float
	waveform: str = "box"
	mix: Optional[Dict[str, float]] = None
	width_steps: Optional[int] = None


@dataclass
class EventMixTemplate:
	"""
    A set of typed event kernels placed at specific phases inside one cycle.

    Typed structure (item 17): n_types EventTypeSpec instances are sampled
    once, then n_events centres are sampled and each centre is assigned a
    type via the layout grammar. All events of the same type share the
    same amplitude/width/waveform/mix exactly.

    centers   : phase in [0, 1) of each event occurrence (length n_events)
    types     : type id per occurrence (length n_events; values < n_types)
    type_specs : per-type parameters (length n_types)
    layout    : name of the sampled type-assignment grammar (metadata)

    For backward compatibility, the `events` accessor returns a list of
    EventSpec views (one per occurrence) so old callers (including
    _render_template's EventMixTemplate branch) keep working unchanged.
    """
	centers: List[float]
	types: List[int]
	type_specs: List[EventTypeSpec]
	center_steps: Optional[List[int]] = None
	layout: str = "unknown"
	forecast_overlap: bool = False
	forecast_overlap_target_t: Optional[float] = None
	forecast_overlap_phase: Optional[float] = None

	@property
	def events(self) -> List[EventSpec]:
		out: List[EventSpec] = []
		for c, t in zip(self.centers, self.types):
			spec = self.type_specs[t]
			out.append(EventSpec(
				center=float(c),
				amplitude=float(spec.amplitude),
				width=float(spec.width),
				waveform=str(spec.waveform),
				mix=(dict(spec.mix) if spec.mix is not None else None),
			))
		return out


@dataclass
class MotifShapeSpec:
	"""
    One reusable sub-shape for MotifSlotTemplate.

    values     : samples of the shape over local slot phase [0, 1].
    scale      : per-symbol amplitude scale applied at render time.
    offset     : per-symbol level offset applied at render time.
    method     : interpolation branch used to sample/render the shape.
    bridge     : whether the primitive was sampled with matched endpoints.
    spike_meta : optional large-kernel augmentations added before scale/offset.
    """
	values: List[float]
	scale: float = 1.0
	offset: float = 0.0
	method: str = "unknown"
	bridge: bool = True
	spike_meta: Optional[List[Dict[str, Any]]] = None


@dataclass
class MotifSlotTemplate:
	"""
    Symbolic equal-slot motif with genuinely different sub-shapes per symbol.

    symbols : one integer symbol per equal-width slot.
              Example [0,0,0,0,0,1,1] = xxxxxoo.
    shapes  : MotifShapeSpec objects indexed by symbols. Each symbol has its
              own sampled atomic shape, scale, and offset.
    layout  : name of the sampled assignment grammar used for metadata.
    distinctness_ok : True if every symbol's sub-shape passed the
              distinctness check; False if at least one symbol was a
              fallback after the retry budget was exhausted (the motif
              may have effectively collapsed to fewer distinct symbols).
    """
	symbols: List[int]
	shapes: List[MotifShapeSpec]
	layout: str = "unknown"
	counts: Optional[List[int]] = None
	distinctness_ok: bool = True
	calendar_archetype: Optional[str] = None
	slot_width: Optional[int] = None


# ── Waveform kernel library ──

def _render_waveform(waveform: str, phi: np.ndarray) -> np.ndarray:
	"""
    Render a single named waveform for phase array phi ∈ [0, 1).

    Returned values are in [-1, 1] (or [0, 1] for one-sided shapes).
    The caller scales by amplitude.
    """
	if waveform == "box":
		return np.where(phi < 0.5, 1.0, -1.0).astype(float)

	elif waveform == "triangle":
		return (1.0 - 4.0 * np.abs(phi - 0.5)).clip(-1, 1)

	elif waveform == "half_sine":
		return np.sin(np.pi * phi)

	elif waveform == "gaussian":
		# std ≈ 0.15 of cycle width so it fits inside the window
		return np.exp(-0.5 * ((phi - 0.5) / 0.15) ** 2)

	elif waveform == "exp_decay":
		# Fast rise at phi=0, exponential decay
		return np.exp(-5.0 * phi)

	elif waveform == "double_exp":
		# Symmetric: rises then decays (like a bump)
		return np.exp(-8.0 * np.abs(phi - 0.5))

	elif waveform == "saw":
		return 1.0 - 2.0 * phi  # linear ramp from +1 to -1

	else:
		raise ValueError(f"Unknown waveform '{waveform}'. "
						 "Choose: box | triangle | half_sine | gaussian | "
						 "exp_decay | double_exp | saw")


# ── Shared kernel renderer + amplitude sampler ──
#
# Single source of truth for narrow recurring kernels. Used by:
#   - PeriodicLayer._sample_spike_overlay   (seasonal spikes)
#   - _sample_event_mix / _render_event     (phase-local events)
#
# A "kernel" here is a length-K_int 1-D array, zero outside the support
# window, peaking at a configurable amplitude. The shape is one of the
# named waveforms above (rendered over a centred local phase). Bridge-
# safety (kernel ends at zero) is guaranteed for finite-support shapes
# (gaussian uses the analytic form which decays smoothly to ≈0).


def _sample_kernel_amplitude(
		rng: np.random.Generator,
		*,
		use_log: bool,
		log_range: Tuple[float, float],
		extreme_prob: float,
		extreme_range: Tuple[float, float],
		legacy_range: Optional[Tuple[float, float]] = None,
) -> float:
	"""Sample a non-negative amplitude (sign applied by caller).

    When use_log=True, samples log-uniform over [log_range], with probability
    extreme_prob from the heavy-tail [extreme_range]. When use_log=False,
    falls back to uniform over legacy_range (backward-compatible behaviour).

    Real-world recurring-event magnitudes are roughly log-distributed; a
    uniform sampler over [a, b] puts equal mass on the lower and upper
    octaves and underweights the middle. Log-uniform corrects this.
    """
	if not use_log:
		if legacy_range is None:
			raise ValueError("legacy_range required when use_log=False")
		return float(rng.uniform(*legacy_range))
	if extreme_prob > 0.0 and rng.random() < extreme_prob:
		lo, hi = extreme_range
	else:
		lo, hi = log_range
	lo = max(float(lo), 1e-6)
	hi = max(float(hi), lo * (1.0 + 1e-6))
	return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _apply_width_amp_coupling(
		width_frac: float, amplitude: float, coupling: float
) -> float:
	"""Weakly couple width to amplitude: large events tend to be wider.

    width *= 1 + coupling * log(|amp|+1). Coupling=0 disables. Default
    0.02 gives a ~6% width increase for a 20× amplitude event, ~10% for
    100× — enough to be realistic, small enough not to dominate width
    sampling.
    """
	if coupling <= 0.0:
		return width_frac
	factor = 1.0 + coupling * float(np.log1p(abs(amplitude)))
	return float(width_frac) * factor


def _render_kernel(
		waveform: str,
		K_int: int,
		amplitude: float,
) -> np.ndarray:
	"""Render a length-K_int kernel of the given waveform, peaking at
    amplitude. Output is 1-D; caller is responsible for placement.

    The kernel is rendered over local phase phi = i/(K_int-1) ∈ [0, 1] so
    the underlying _render_waveform gets the same parameterisation it does
    inside EventMixTemplate. For symmetric finite-support waveforms (
    triangle, half_sine, gaussian, double_exp), the kernel is centred at
    K_int//2 and tapers to ≈0 at the boundaries — bridge-safe when added
    to a cycle template that already has bridge=True.
    """
	if K_int < 2:
		return np.array([float(amplitude)])
	phi = np.linspace(0.0, 1.0, K_int, endpoint=True)
	base = _render_waveform(waveform, phi)
	# Normalise to peak magnitude 1 so amplitude semantics are consistent
	# across waveforms (a "5x amplitude spike" peaks at ±5 regardless of
	# whether it is gaussian or triangle).
	peak = float(np.max(np.abs(base)))
	if peak < 1e-12:
		return np.zeros(K_int)
	return amplitude * (base / peak)


def _render_event(event: EventSpec, phase: np.ndarray) -> np.ndarray:
	"""
    Render one EventSpec onto a phase array ∈ [0, 1).

    Wraps around cycle boundaries so events near phase=0 or phase=1
    bleed correctly.
    """
	w = max(event.width, 1e-6)
	# Wrapped distance to event centre on the unit circle
	delta = (phase - event.center + 0.5) % 1.0 - 0.5  # ∈ [-0.5, 0.5)
	# Local phase within the kernel window: 0 at left edge, 1 at right edge
	inside = np.abs(delta) <= (w / 2)
	phi_local = np.where(inside, delta / w + 0.5, 0.0)  # 0–1 inside window

	if event.mix:
		total_w = sum(event.mix.values()) + 1e-12
		kernel = sum(
			wt * _render_waveform(wf, phi_local)
			for wf, wt in event.mix.items()
		) / total_w
	else:
		kernel = _render_waveform(event.waveform, phi_local)

	return np.where(inside, event.amplitude * kernel, 0.0)


# ── Template renderers ──

def _render_template(
		template: Union[SlotTemplate, PiecewiseTemplate, EventMixTemplate, MotifSlotTemplate, CanonicalWaveTemplate],
		phase: np.ndarray,
) -> np.ndarray:
	"""
    Render any TemplateSpec onto a phase array ∈ [0, 1).
    Returns an array of the same shape as `phase`.
    """
	if isinstance(template, SlotTemplate):
		n = len(template.symbols)
		if n == 0 or not template.levels:
			return np.zeros_like(phase)
		slot_idx = (phase * n).astype(int).clip(0, n - 1)
		symbols = np.asarray(template.symbols, dtype=int)
		levels = np.asarray(template.levels, dtype=float)
		# Two-step lookup: position -> type -> level.
		return levels[symbols[slot_idx]]

	elif isinstance(template, PiecewiseTemplate):
		symbols = np.asarray(template.symbols, dtype=int)
		levels = np.asarray(template.levels, dtype=float)
		block_levels = levels[symbols]
		if template.block_lengths is not None:
			lengths = np.asarray(template.block_lengths, dtype=np.int64)
			if lengths.size != len(block_levels) or np.any(lengths <= 0):
				raise ValueError("PiecewiseTemplate block_lengths must be positive and match n_blocks")
			total = int(lengths.sum())
			if total <= 0:
				raise ValueError("PiecewiseTemplate block_lengths must have positive sum")
			edges = np.concatenate(([0.0], np.cumsum(lengths, dtype=float) / float(total)))
			edges[-1] = 1.0
		else:
			# Backward-compatible legacy direct construction.
			widths = np.asarray(template.widths, dtype=float)
			if widths.size != len(block_levels) or np.any(widths <= 0):
				raise ValueError("PiecewiseTemplate widths must be positive and match n_blocks")
			widths = widths / widths.sum()
			edges = np.concatenate(([0.0], np.cumsum(widths)))
			edges[-1] = 1.0
		out = np.empty_like(phase, dtype=float)
		for i, lv in enumerate(block_levels):
			if i == len(block_levels) - 1:
				mask = (phase >= edges[i]) & (phase <= 1.0)
			else:
				mask = (phase >= edges[i]) & (phase < edges[i + 1])
			out[mask] = lv
		return out

	elif isinstance(template, EventMixTemplate):
		out = np.zeros_like(phase)
		for ev in template.events:
			out = out + _render_event(ev, phase)
		# Demean to remove systematic positive DC bias from one-sided-positive
		# waveforms (gaussian/half_sine/double_exp/exp_decay). Without this,
		# multiplicative mode (signal * (1 + effect)) systematically inflates
		# rather than modulates the signal.
		out = out - out.mean()
		return out

	elif isinstance(template, MotifSlotTemplate):
		n_slots = len(template.symbols)
		if n_slots == 0 or not template.shapes:
			return np.zeros_like(phase)

		x = phase * n_slots
		slot_idx = x.astype(int).clip(0, n_slots - 1)
		local_phase = x - slot_idx
		symbols = np.asarray(template.symbols, dtype=int)
		slot_symbols = symbols[slot_idx]

		out = np.zeros_like(phase, dtype=float)
		for sym_id, shape in enumerate(template.shapes):
			mask = slot_symbols == sym_id
			if not np.any(mask):
				continue
			vals = np.asarray(shape.values, dtype=float)
			if vals.size == 0:
				continue
			if vals.size == 1:
				rendered = np.full(np.sum(mask), vals[0], dtype=float)
			elif getattr(shape, "method", "") == "piecewise_constant":
				idx = np.floor(local_phase[mask] * vals.size).astype(int)
				idx = np.clip(idx, 0, vals.size - 1)
				rendered = vals[idx]
			else:
				grid = np.linspace(0.0, 1.0, vals.size)
				rendered = np.interp(local_phase[mask], grid, vals)
			out[mask] = shape.offset + shape.scale * rendered
		return out

	elif isinstance(template, CanonicalWaveTemplate):
		wf = str(template.waveform)
		phi = np.asarray(phase, dtype=float) % 1.0
		if wf == "square":
			duty = float(np.clip(template.duty, 0.05, 0.95))
			base = np.where(phi < duty, 1.0, -1.0).astype(float)
			# Remove the duty-cycle DC offset and renormalize the peak.
			base = base - (2.0 * duty - 1.0)
		elif wf == "triangle":
			base = _render_waveform("triangle", phi)
		elif wf in ("saw", "sawtooth"):
			base = _render_waveform("saw", phi)
		elif wf == "sine":
			base = np.sin(2.0 * np.pi * phi)
		else:
			raise ValueError(
				f"Unknown canonical waveform {wf!r}. "
				"Expected square | triangle | sawtooth | sine."
			)
		peak = float(np.max(np.abs(base)))
		if peak > 1e-12:
			base = base / peak
		return float(template.bias) + float(template.amplitude) * base

	else:
		raise TypeError(f"Unknown template type: {type(template)}")


# ── Shared structural-typing helpers (item 18) ──
#
# These free functions are the single source of truth for the typed
# template grammar used uniformly across SlotTemplate, PiecewiseTemplate,
# EventMixTemplate, and MotifSlotTemplate. Each typed template samples
#   1) n_types (low cardinality, biased toward 2)
#   2) per-type parameters (sampled once)
#   3) counts of positions per type
#   4) a layout grammar (contiguous_blocks, rotated_blocks, clustered_runs,
#      random_assignment) that assigns types to positions.
# Two positions of the same type share parameters EXACTLY — that is the
# inductive bias that lets a no-covariate FM learn latent phase typology
# rather than fitting IID magnitudes.


def _layout_typed_symbols(
		counts: List[int],
		layout: str,
		rng: np.random.Generator,
) -> List[int]:
	"""Arrange typed symbols into a positional sequence.

    The layout grammar is intentionally broader than calendar-like contiguous
    blocks. It includes random assignment, clustered runs, alternating symbols,
    approximate palindromes, and bursty runs while preserving the requested
    per-symbol counts exactly.
    """
	counts = [int(max(0, c)) for c in counts]
	n_shapes = len(counts)
	n_slots = sum(counts)
	if n_slots <= 0 or n_shapes <= 0:
		return []
	order = list(rng.permutation(n_shapes))

	def _flat_random() -> List[int]:
		symbols: List[int] = []
		for sym, c in enumerate(counts):
			symbols.extend([sym] * c)
		rng.shuffle(symbols)
		return [int(x) for x in symbols]

	if layout == "random_assignment":
		return _flat_random()

	if layout == "alternating":
		remaining = counts[:]
		symbols: List[int] = []
		prev: Optional[int] = None
		for _ in range(n_slots):
			choices = [i for i, c in enumerate(remaining) if c > 0 and i != prev]
			if not choices:
				choices = [i for i, c in enumerate(remaining) if c > 0]
			weights = np.array([remaining[i] for i in choices], dtype=float)
			weights = weights / weights.sum()
			sym = int(rng.choice(choices, p=weights))
			symbols.append(sym)
			remaining[sym] -= 1
			prev = sym
		return symbols

	if layout == "palindrome":
		odd = [i for i, c in enumerate(counts) if c % 2 == 1]
		if len(odd) <= 1:
			half: List[int] = []
			middle: List[int] = []
			for sym, c in enumerate(counts):
				half.extend([sym] * (c // 2))
				if c % 2 == 1:
					middle = [sym]
			rng.shuffle(half)
			return [int(x) for x in (half + middle + list(reversed(half)))]
		# Fall through to a less restrictive non-grid grammar when exact
		# palindrome counts are impossible.
		layout = "bursty_runs"

	if layout == "clustered_runs":
		runs = []
		for sym in order:
			c = counts[sym]
			if c <= 0:
				continue
			max_runs = min(c, max(1, int(np.ceil(np.sqrt(c)))))
			n_runs = _inclusive_int(rng, (1, max_runs))
			cuts = (np.sort(rng.choice(c - 1, size=n_runs - 1, replace=False) + 1)
					if n_runs > 1 and c > 1 else [])
			parts = np.diff(np.concatenate(([0], cuts, [c]))).astype(int).tolist()
			for part in parts:
				runs.append((sym, int(part)))
		rng.shuffle(runs)
		symbols: List[int] = []
		for sym, length in runs:
			symbols.extend([sym] * length)
		return [int(x) for x in symbols]

	if layout == "bursty_runs":
		remaining = counts[:]
		symbols: List[int] = []
		prev: Optional[int] = None
		while sum(remaining) > 0:
			choices = [i for i, c in enumerate(remaining) if c > 0 and i != prev]
			if not choices:
				choices = [i for i, c in enumerate(remaining) if c > 0]
			weights = np.array([remaining[i] for i in choices], dtype=float)
			weights = weights / weights.sum()
			sym = int(rng.choice(choices, p=weights))
			# Geometric burst length, capped by remaining count.
			burst = min(remaining[sym], max(1, int(rng.geometric(0.45))))
			symbols.extend([sym] * burst)
			remaining[sym] -= burst
			prev = sym
		return [int(x) for x in symbols]

	# Contiguous blocks and rotated blocks both start from a block layout.
	symbols: List[int] = []
	for sym in order:
		symbols.extend([sym] * counts[sym])

	if layout == "rotated_blocks":
		shift = int(rng.integers(0, max(n_slots, 1)))
		symbols = symbols[shift:] + symbols[:shift]

	return [int(x) for x in symbols]


def _sample_n_types(
		rng: np.random.Generator,
		weights: Dict[int, float],
		max_types: int,
) -> int:
	"""Sample number of types ∈ keys(weights), capped at max_types.

    Latent phase grammars may have low or moderate cardinality. Defaults are intentionally broad rather than calendar-shaped.
    """
	valid = {int(k): float(v) for k, v in weights.items()
			 if int(k) >= 1 and int(k) <= max_types}
	if not valid:
		return 1
	keys = list(valid.keys())
	probs = np.array([valid[k] for k in keys], dtype=float)
	if probs.sum() <= 0:
		return min(keys)
	probs = probs / probs.sum()
	return int(rng.choice(keys, p=probs))


def _sample_typed_counts(
		n_positions: int,
		n_types: int,
		rng: np.random.Generator,
) -> List[int]:
	"""Sample positive integer counts that sum to n_positions, one per type.

    Each type gets at least one position. Distribution is Dirichlet-like
    (Dirichlet(1) over the residual after the +1 floor) for moderate
    spread without extreme degeneracy.
    """
	if n_types <= 1 or n_positions <= n_types:
		base = [max(1, n_positions // max(n_types, 1))] * n_types
		diff = n_positions - sum(base)
		i = 0
		while diff != 0 and n_types > 0:
			base[i % n_types] += int(np.sign(diff))
			diff -= int(np.sign(diff))
			i += 1
		return [max(1, c) for c in base]
	residual = n_positions - n_types
	probs = rng.dirichlet(np.full(n_types, 1.0))
	raw = rng.multinomial(residual, probs)
	return [int(c) + 1 for c in raw]


# ── Core layer ──

class LatentCalendarLayer:
	"""
    Latent calendar layer.

    A date-free calendar simulator expressed as latent periodic bases plus a
    convex mixer gate:
      - no real dates, named calendar fields, or fixed unit semantics
      - K may be greater than 2
      - bases may be blocky slots, piecewise blocks, event kernels, or motifs
      - mixer gates may be periodic duty-cycle, smooth softmax, or cycle-snapped

    Each call samples LatentCalendarBasis objects whose cycle lengths are drawn
    from scale-free period priors and optional neutral ratio coupling.
    """

	def __call__(
			self,
			signal: np.ndarray,
			T: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			C: Optional[int] = None,
			seasonal_periods: Optional[List[float]] = None,
	) -> Tuple[np.ndarray, dict]:
		meta: dict = {
			"layer": "LatentCalendarLayer",
			"latent_calendar_bases": [],
		}
		context_len = int(C if C is not None else getattr(config, "C", T))
		t_arr = np.arange(T, dtype=float)

		validate_effect = bool(getattr(config, "schedule_effect_validation_enabled", True))
		max_effect_attempts = (
			max(1, int(getattr(config, "schedule_effect_max_retries", 12)))
			if validate_effect else 1
		)
		rejection_reasons: Dict[str, int] = {}
		bases: List[LatentCalendarBasis] = []
		basis_rows: List[np.ndarray] = []
		weights: Optional[np.ndarray] = None
		gate_meta: dict = {}
		mixed_effect: Optional[np.ndarray] = None
		basis_stats: List[dict] = []

		for layer_attempt in range(max_effect_attempts):
			bases = self._sample_components(
				T, context_len, config, rng, seasonal_periods=seasonal_periods,
			)
			if not bases:
				return signal, meta

			basis_rows = []
			basis_stats = []
			basis_invalid = False
			for basis_spec in bases:
				raw_effect = self._render_component(basis_spec, t_arr)
				# Acceptance is based only on the forecast context. A favorable
				# or unfavorable realization in the target horizon must not
				# decide whether a context enters the training distribution.
				context_effect = raw_effect[:context_len]
				stats = self._effect_variation_stats(context_effect)
				basis_stats.append(stats)
				if validate_effect and self._effect_is_near_constant(context_effect, config):
					basis_invalid = True
					rejection_reasons["near_constant_basis"] = (
						rejection_reasons.get("near_constant_basis", 0) + 1
					)
					break
				basis_rows.append(float(basis_spec.strength) * raw_effect)
			if basis_invalid:
				continue

			basis = np.vstack(basis_rows)
			weights, gate_meta = self._sample_gate_weights(
				len(bases), T, bases, config, rng, C=context_len,
			)
			mixed_effect = np.sum(weights * basis, axis=0)
			if validate_effect and self._effect_is_near_constant(
					mixed_effect[:context_len], config):
				rejection_reasons["near_constant_mixed_effect"] = (
					rejection_reasons.get("near_constant_mixed_effect", 0) + 1
				)
				continue
			break
		else:
			raise RuntimeError(
				"LatentCalendarLayer failed to sample a non-degenerate rendered "
				"effect within schedule_effect_max_retries; "
				f"reasons={rejection_reasons}"
			)

		assert mixed_effect is not None
		assert weights is not None
		meta["latent_calendar_bases"] = [
			{**self._component_metadata(b), "rendered_effect_stats": stats}
			for b, stats in zip(bases, basis_stats)
		]
		mixed_stats = self._effect_variation_stats(mixed_effect[:context_len])
		meta["latent_effect_validation"] = {
			"enabled": validate_effect,
			"attempts": int(layer_attempt + 1),
			"rejections": int(sum(rejection_reasons.values())),
			"rejection_reasons": dict(rejection_reasons),
			"mixed_effect_stats": mixed_stats,
		}
		meta["latent_effect_rms"] = float(mixed_stats["rms"])
		application_mode, carrier_meta = self._sample_application_mode(
			signal, config.schedule_mode_weights, rng,
		)
		signal, application_meta = self._apply_schedule_field(
			signal, mixed_effect, application_mode, config=config, rng=rng,
		)

		meta.update({
			"application_mode": application_mode,
			"n_bases": len(bases),
			"convex_weights_sum_min": float(np.min(np.sum(weights, axis=0))),
			"convex_weights_sum_max": float(np.max(np.sum(weights, axis=0))),
			"mixer_gate": gate_meta,
		})
		meta.update(carrier_meta)
		if application_meta is not None:
			meta["application_transform"] = application_meta
		return signal, meta

	@staticmethod
	def _effect_variation_stats(effect: np.ndarray) -> dict:
		"""Compact diagnostics for rendered latent effects."""
		e = np.asarray(effect, dtype=float)
		if e.size == 0:
			return {"mean": 0.0, "std": 0.0, "rms": 0.0, "min": 0.0, "max": 0.0, "span": 0.0}
		return {
			"mean": float(np.mean(e)),
			"std": float(np.std(e)),
			"rms": float(np.sqrt(np.mean(np.square(e)))),
			"min": float(np.min(e)),
			"max": float(np.max(e)),
			"span": float(np.max(e) - np.min(e)),
		}

	@staticmethod
	def _effect_is_near_constant(
			effect: np.ndarray, config: "GeneratorConfig",
	) -> bool:
		"""Return True when a rendered latent effect has negligible variation.

		The test is applied before observation noise and before the calendar field
		is composed with the carrier.  It is intentionally scale-aware: a small
		but genuinely varying structural effect is valid, while exact/near-exact
		constant templates are resampled.
		"""
		e = np.asarray(effect, dtype=float)
		if e.size <= 1 or not np.all(np.isfinite(e)):
			return True
		rtol = max(0.0, float(getattr(config, "schedule_effect_near_constant_rtol", 1e-10)))
		atol = max(0.0, float(getattr(config, "schedule_effect_near_constant_atol", 1e-12)))
		mean_abs = abs(float(np.mean(e)))
		std = float(np.std(e))
		return std <= atol + rtol * (mean_abs + 1.0)

	@staticmethod
	def _carrier_is_effectively_zero(
			signal: np.ndarray,
			atol: float = 1e-12,
	) -> bool:
		"""Return True only for carriers with effectively zero absolute energy.

		A constant non-zero carrier is intentionally *not* treated as empty: it
		can be modulated meaningfully by multiplicative or gate application.
		Non-finite carriers are left for numerical validation rather than being
		masked by mode conditioning.
		"""
		x = np.asarray(signal, dtype=float)
		if x.size == 0:
			return True
		if not np.all(np.isfinite(x)):
			return False
		return float(np.max(np.abs(x))) <= float(atol)

	@classmethod
	def _sample_application_mode(
			cls,
			signal: np.ndarray,
			mode_weights: Dict[str, float],
			rng: np.random.Generator,
	) -> Tuple[str, dict]:
		"""Sample a schedule application mode compatible with carrier energy.

		Multiplication and gating cannot create structure from a zero carrier.
		When the carrier is effectively zero, additive application is therefore
		the only legal mode.  If a stochastic draw reaches this state while the
		component deliberately excludes additive application, reject the draw so
		the normal bounded retry path can resample it.
		"""
		x = np.asarray(signal, dtype=float)
		if x.size:
			carrier_max_abs = float(np.max(np.abs(x)))
			carrier_rms = float(np.sqrt(np.mean(np.square(x))))
		else:
			carrier_max_abs = 0.0
			carrier_rms = 0.0

		carrier_is_zero = cls._carrier_is_effectively_zero(x)
		meta = {
			"carrier_effectively_zero": bool(carrier_is_zero),
			"carrier_max_abs_before_calendar": carrier_max_abs,
			"carrier_rms_before_calendar": carrier_rms,
			"application_mode_conditioned": False,
		}

		if not carrier_is_zero:
			return _weighted_choice(mode_weights, rng), meta

		additive_weight = max(0.0, float(mode_weights.get("additive", 0.0)))
		if additive_weight <= 0.0:
			raise _StructuralGenerationReject(
				"zero_carrier_without_additive_schedule_mode"
			)

		meta["application_mode_conditioned"] = True
		meta["requested_mode_weights"] = {
			str(k): float(v) for k, v in mode_weights.items()
		}
		return "additive", meta

	@staticmethod
	def _apply_schedule_field(
			signal: np.ndarray,
			effect: np.ndarray,
			mode: str,
			config: Optional["GeneratorConfig"] = None,
			rng: Optional[np.random.Generator] = None,
	) -> Tuple[np.ndarray, Optional[dict]]:
		"""Apply the final mixed latent-calendar field to the signal."""
		if mode == "additive":
			return signal + effect, None
		if mode == "multiplicative":
			return signal * (1.0 + effect), None
		if mode == "gate":
			e_min = float(np.min(effect))
			e_max = float(np.max(effect))
			rng_e = e_max - e_min
			if rng_e < 1e-12:
				raise ValueError(
					"LatentCalendarLayer gate application requires a non-constant "
					"mixed effect; refusing to replace a constant gate source with identity."
				)
			gate = (effect - e_min) / (rng_e + 1e-12)
			return signal * gate, {
				"kind": "latent_calendar_application",
				"source": "minmax_mixed_effect",
				"gate_mean": float(np.mean(gate)),
			}
		raise ValueError(
			f"Unknown schedule application mode {mode!r}; "
			"expected additive | multiplicative | gate."
		)

	def _render_component(
			self,
			comp: LatentCalendarBasis,
			t_arr: np.ndarray,
	) -> np.ndarray:
		"""Render one latent phase-grammar component as a basis vector."""
		phase = ((t_arr + comp.phase_offset) / comp.period) % 1.0
		if hasattr(comp, "_state_templates"):
			cycle_idx = np.floor((t_arr + comp.phase_offset) / comp.period).astype(int)
			cycle_min = int(getattr(comp, "_cycle_state_min"))
			cycle_states = np.asarray(getattr(comp, "_cycle_states"), dtype=int)
			rel = np.clip(cycle_idx - cycle_min, 0, len(cycle_states) - 1)
			state_idx = cycle_states[rel]
			effect = np.zeros_like(phase, dtype=float)
			for sid, tpl in enumerate(getattr(comp, "_state_templates")):
				mask = state_idx == sid
				if np.any(mask):
					effect[mask] = _render_template(tpl, phase[mask])
			return effect
		return _render_template(comp.template, phase)

	def _sample_gate_weights(
			self,
			n_components: int,
			T: int,
			components: List[LatentCalendarBasis],
			config: "GeneratorConfig",
			rng: np.random.Generator,
			C: Optional[int] = None,
	) -> Tuple[np.ndarray, dict]:
		"""Sample convex mixer weights over latent-calendar bases.

		Mixer families:
		  periodic      : square-wave / duty-cycle gate; exact complement for K=2
		  soft          : smooth time-varying softmax logits
		  cycle_snapped : softmax logits held constant over latent cycles
		"""
		if n_components <= 1:
			return np.ones((1, T), dtype=float), {
				"family": "single_component",
				"temperature": 1.0,
			}

		family = _weighted_choice(
			getattr(config, "schedule_mixer_gate_mode_weights", {"soft": 1.0}), rng
		)
		if family == "periodic":
			return self._sample_periodic_gate_weights(
				n_components, T, config, rng, C=C,
			)

		degree, temperature = self._sample_gate_temperature(config, rng)
		if family == "cycle_snapped":
			logits, snap_meta = self._sample_cycle_snapped_gate_logits(
				n_components, T, components, config, rng,
			)
		elif family == "soft":
			logits = self._sample_smooth_gate_logits(n_components, T, config, rng)
			snap_meta = {}
		else:
			raise ValueError(
				f"Unknown schedule mixer gate family {family!r}; "
				"expected periodic | soft | cycle_snapped."
			)

		z = logits / max(float(temperature), 1e-6)
		z = z - np.max(z, axis=0, keepdims=True)
		exp_z = np.exp(z)
		weights = exp_z / (np.sum(exp_z, axis=0, keepdims=True) + 1e-12)
		entropy = -np.sum(weights * np.log(weights + 1e-12), axis=0)
		gate_meta = {
			"family": str(family),
			"degree": degree,
			"temperature": float(temperature),
			"mean_entropy": float(np.mean(entropy)),
			"mean_max_weight": float(np.mean(np.max(weights, axis=0))),
		}
		gate_meta.update(snap_meta)
		return weights, gate_meta

	def _sample_periodic_gate_weights(
			self,
			n_components: int,
			T: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			C: Optional[int] = None,
	) -> Tuple[np.ndarray, dict]:
		"""Periodic duty-cycle mixer.

		For K=2 this implements the user-facing construction exactly:
			w_0(t)=g(t), w_1(t)=1-g(t).
		For K>2 it generalizes to softened periodic categorical windows.
		"""
		fixed_period = getattr(config, "schedule_gate_fixed_period", None)
		fixed_duty = getattr(config, "schedule_gate_fixed_duty_cycle", None)
		period_range = getattr(config, "schedule_gate_period_range", (8, max(8, min(T, 512))))
		period_mode = getattr(config, "schedule_gate_period_mode", "absolute_steps")
		if fixed_period is not None:
			p_int = int(max(2, round(float(fixed_period))))
			period_range = (p_int, p_int)
			period_mode = "absolute_steps"

		requested_duty = None
		if fixed_duty is not None:
			requested_duty = float(np.clip(float(fixed_duty), 1e-4, 0.9999))

		gate, gate_meta = _sample_periodic_gate(
			T, rng,
			getattr(config, "schedule_gate_duty_mode_weights"),
			getattr(config, "schedule_gate_duty_ranges"),
			getattr(config, "schedule_gate_edge_softness_range"),
			period_range=period_range,
			requested_duty=requested_duty,
			context_length=int(C if C is not None else getattr(config, "C", T)),
			period_mode=period_mode,
			visible_cycle_mode_weights=getattr(config, "schedule_gate_visible_cycle_mode_weights", None),
			visible_cycle_ranges=getattr(config, "schedule_gate_visible_cycle_ranges", None),
			visible_cycle_sampling=getattr(config, "schedule_gate_visible_cycle_sampling", "log_uniform"),
			min_period=int(getattr(config, "schedule_gate_min_period", 8)),
			max_period_frac_of_context=float(getattr(config, "schedule_gate_max_period_frac_of_context", 0.95)),
			period_sampling=getattr(config, "schedule_gate_period_sampling", "log_uniform"),
		)

		if n_components == 2:
			weights = np.vstack([gate, 1.0 - gate])
			entropy = -np.sum(weights * np.log(weights + 1e-12), axis=0)
			meta = {
				"family": "periodic",
				"periodic_kind": "binary_complement",
				"mean_entropy": float(np.mean(entropy)),
				"mean_max_weight": float(np.mean(np.max(weights, axis=0))),
			}
			meta.update(gate_meta)
			return weights, meta

		period = float(gate_meta.get("period", max(2.0, float(fixed_period or 8.0))))
		edge_softness = float(gate_meta.get("edge_softness", 20.0))
		phase_origin = float(gate_meta.get("phase_center", rng.random()))
		t_arr = np.arange(T, dtype=float)
		phase = ((t_arr / max(period, 1.0)) - phase_origin) % 1.0

		if requested_duty is not None:
			widths = np.full(n_components, requested_duty, dtype=float)
			centers = (np.arange(n_components, dtype=float) / n_components) % 1.0
		else:
			widths = rng.dirichlet(np.full(n_components, 1.0))
			edges = np.concatenate(([0.0], np.cumsum(widths)))
			centers = (edges[:-1] + 0.5 * widths) % 1.0

		raw = np.zeros((n_components, T), dtype=float)
		for k in range(n_components):
			distance = np.abs((phase - centers[k] + 0.5) % 1.0 - 0.5)
			raw[k] = _stable_sigmoid(edge_softness * (0.5 * widths[k] - distance))
		weights = raw / (np.sum(raw, axis=0, keepdims=True) + 1e-12)
		entropy = -np.sum(weights * np.log(weights + 1e-12), axis=0)
		meta = {
			"family": "periodic",
			"periodic_kind": "categorical_windows",
			"component_widths": [float(x) for x in widths],
			"component_centers": [float(x) for x in centers],
			"mean_entropy": float(np.mean(entropy)),
			"mean_max_weight": float(np.mean(np.max(weights, axis=0))),
		}
		meta.update(gate_meta)
		return weights, meta

	@staticmethod
	def _sample_gate_temperature(
			config: "GeneratorConfig", rng: np.random.Generator,
	) -> Tuple[str, float]:
		weights = getattr(config, "schedule_gate_temperature_mode_weights", None)
		if weights:
			degree = _weighted_choice(weights, rng)
		else:
			degree = "medium"
		ranges = getattr(config, "schedule_gate_temperature_ranges", {}) or {}
		lo, hi = ranges.get(degree, (0.20, 1.00))
		lo = max(float(lo), 1e-6)
		hi = max(float(hi), lo * (1.0 + 1e-6))
		return str(degree), float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

	@staticmethod
	def _sample_log_uniform_range(
			range_pair: Tuple[float, float], rng: np.random.Generator,
	) -> float:
		lo, hi = range_pair
		lo = max(float(lo), 1e-6)
		hi = max(float(hi), lo * (1.0 + 1e-6))
		return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

	def _sample_smooth_gate_logits(
			self,
			n_components: int,
			T: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> np.ndarray:
		scales = np.empty(n_components, dtype=float)
		rates = np.empty(n_components, dtype=float)
		biases = np.empty(n_components, dtype=float)
		for k in range(n_components):
			scales[k] = self._sample_log_uniform_range(
				getattr(config, "schedule_gate_logit_scale_range", (0.5, 4.0)), rng,
			)
			rates[k] = self._sample_log_uniform_range(
				getattr(config, "schedule_gate_L_range", (0.0008, 0.006)), rng,
			)
			bias_scale = self._sample_log_uniform_range(
				getattr(config, "schedule_gate_bias_scale_range", (0.1, 1.5)), rng,
			)
			biases[k] = rng.normal(0.0, bias_scale)

		rho = np.exp(-10.0 * np.clip(rates, 1e-5, 0.25))
		innovation_scale = np.sqrt(np.maximum(1.0 - rho * rho, 1e-8))
		state = rng.normal(size=n_components)
		logits = np.empty((n_components, T), dtype=float)
		if T:
			logits[:, 0] = scales * np.tanh(state) + biases
		if T > 1:
			innovations = rng.normal(size=(T - 1, n_components))
			for t in range(1, T):
				state = rho * state + innovation_scale * innovations[t - 1]
				logits[:, t] = scales * np.tanh(state) + biases
		return logits

	def _sample_cycle_snapped_gate_logits(
			self,
			n_components: int,
			T: int,
			components: List[LatentCalendarBasis],
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> Tuple[np.ndarray, dict]:
		ref_idx = int(rng.integers(0, len(components)))
		ref = components[ref_idx]
		t_arr = np.arange(T, dtype=float)
		cycle_idx = np.floor((t_arr + ref.phase_offset) / ref.period).astype(int)
		cycles = np.unique(cycle_idx)
		if len(cycles) <= 1:
			return self._sample_smooth_gate_logits(n_components, T, config, rng), {
				"snap_fallback": "single_visible_cycle",
			}
		cycle_min = int(cycles[0])
		rel = np.clip(cycle_idx - cycle_min, 0, len(cycles) - 1)
		logits_by_cycle = self._sample_smooth_gate_logits(
			n_components, len(cycles), config, rng,
		)
		return logits_by_cycle[:, rel], {
			"snap_reference_component": ref_idx,
			"snap_reference_period": float(ref.period),
			"snap_n_cycles": int(len(cycles)),
		}

	@staticmethod
	def _component_metadata(comp: LatentCalendarBasis) -> dict:
		grid_info = getattr(comp, "_grid_prior", None)
		comp_meta = {
			"period": float(comp.period),
			"phase_offset": float(comp.phase_offset),
			"strength": float(comp.strength),
			"template": type(comp.template).__name__,
			"period_semantics": ("grid_aligned" if grid_info is not None else "continuous"),
			"coupled_to": getattr(comp, "_coupled_to", None),
			"coupling_source": getattr(comp, "_coupling_source", None),
			"coupled_to_basis_index": getattr(comp, "_coupled_to_basis_index", None),
			"relationship_class": getattr(comp, "_relationship_class", "independent"),
			"coupled_ratio": getattr(comp, "_coupled_ratio", None),
			"coupled_ratio_requested": getattr(comp, "_coupled_ratio_requested", None),
			"coupling_mode": getattr(comp, "_coupling_mode", None),
			"coupling_ratio_mode": getattr(comp, "_coupling_ratio_mode", None),
			"coupling_grid_rejections": int(getattr(comp, "_coupling_grid_rejections", 0)),
			"cycle_state_enabled": hasattr(comp, "_state_templates"),
			"grid_alignment": grid_info,
		}
		# Exact relationship metadata is represented as an explicit rational when
		# possible. A finite LCM is reported only for integer parent/child periods.
		ratio_mode = getattr(comp, "_coupling_ratio_mode", None)
		ratio_req = getattr(comp, "_coupled_ratio_requested", None)
		comp_meta["ratio_numerator"] = None
		comp_meta["ratio_denominator"] = None
		comp_meta["joint_superperiod"] = None
		if ratio_req is not None and ratio_mode is not None and str(ratio_mode).endswith("_exact"):
			from fractions import Fraction
			frac = Fraction(float(ratio_req)).limit_denominator(10000)
			comp_meta["ratio_numerator"] = int(frac.numerator)
			comp_meta["ratio_denominator"] = int(frac.denominator)
			parent = getattr(comp, "_coupled_to", None)
			if parent is not None:
				direction = getattr(comp, "_coupling_mode", None)
				joint = (float(frac.denominator) * float(parent) if direction == "subcycle"
						 else float(frac.numerator) * float(parent))
				comp_meta["joint_superperiod"] = float(joint)
		if hasattr(comp, "_state_templates"):
			state_templates = list(getattr(comp, "_state_templates"))
			state_meta = []
			for tpl in state_templates:
				tmp = LatentCalendarBasis(period=float(comp.period), template=tpl, phase_offset=float(comp.phase_offset), strength=float(comp.strength))
				tmp._grid_prior = grid_info  # type: ignore[attr-defined]
				state_meta.append(LatentCalendarLayer._component_metadata(tmp))
			comp_meta.update({
				"n_cycle_states": len(state_templates),
				"cycle_state_sequence": list(getattr(comp, "_cycle_states")),
				"cycle_state_templates": state_meta,
			})
		if isinstance(comp.template, SlotTemplate):
			counts_arr = np.bincount(np.asarray(comp.template.symbols, dtype=int), minlength=len(comp.template.levels))
			width = int(comp.template.slot_width or 0)
			comp_meta.update({
				"n_slots": len(comp.template.symbols),
				"n_types": len(comp.template.levels),
				"layout": comp.template.layout,
				"symbols": list(comp.template.symbols),
				"levels": list(comp.template.levels),
				"slot_width": comp.template.slot_width,
				"requested_active_frac": comp.template.requested_active_frac,
				"realized_active_frac": comp.template.realized_active_frac,
				"symbol_slot_counts": [int(x) for x in counts_arr.tolist()],
				"symbol_sample_counts": [int(x * width) for x in counts_arr.tolist()] if width > 0 else None,
			})
		elif isinstance(comp.template, PiecewiseTemplate):
			sample_counts = [0 for _ in comp.template.levels]
			if comp.template.block_lengths is not None:
				for sym, length in zip(comp.template.symbols, comp.template.block_lengths):
					sample_counts[int(sym)] += int(length)
			comp_meta.update({
				"n_blocks": len(comp.template.symbols),
				"n_types": len(comp.template.levels),
				"layout": comp.template.layout,
				"symbols": list(comp.template.symbols),
				"levels": list(comp.template.levels),
				"block_lengths": (None if comp.template.block_lengths is None else list(comp.template.block_lengths)),
				"min_block_length": (None if comp.template.block_lengths is None else int(min(comp.template.block_lengths))),
				"symbol_sample_counts": sample_counts if comp.template.block_lengths is not None else None,
			})
		elif isinstance(comp.template, EventMixTemplate):
			event_counts = np.bincount(np.asarray(comp.template.types, dtype=int), minlength=len(comp.template.type_specs))
			comp_meta.update({
				"n_events": len(comp.template.centers),
				"n_types": len(comp.template.type_specs),
				"layout": comp.template.layout,
				"types": list(comp.template.types),
				"centers": list(comp.template.centers),
				"center_steps": (None if comp.template.center_steps is None else list(comp.template.center_steps)),
				"event_width_steps": [spec.width_steps for spec in comp.template.type_specs],
				"event_width_fractions": [float(spec.width) for spec in comp.template.type_specs],
				"event_type_occurrence_counts": [int(x) for x in event_counts.tolist()],
				"event_type_specs": [
					{
						"amplitude": float(spec.amplitude), "width": float(spec.width),
						"width_steps": spec.width_steps, "waveform": str(spec.waveform),
						"mix": (None if spec.mix is None else {str(k): float(v) for k, v in spec.mix.items()}),
					} for spec in comp.template.type_specs
				],
				"forecast_overlap": bool(comp.template.forecast_overlap),
				"forecast_overlap_target_t": comp.template.forecast_overlap_target_t,
				"forecast_overlap_phase": comp.template.forecast_overlap_phase,
			})
		if isinstance(comp.template, MotifSlotTemplate):
			spike_counts = [len(s.spike_meta or []) for s in comp.template.shapes]
			motif_counts = np.bincount(np.asarray(comp.template.symbols, dtype=int), minlength=len(comp.template.shapes))
			motif_width = int(comp.template.slot_width or 0)
			comp_meta.update({
				"n_slots": len(comp.template.symbols),
				"n_shapes": len(comp.template.shapes),
				"layout": comp.template.layout,
				"counts": comp.template.counts,
				"symbols": comp.template.symbols,
				"distinctness_ok": bool(comp.template.distinctness_ok),
				"calendar_archetype": comp.template.calendar_archetype,
				"slot_width": comp.template.slot_width,
				"shape_methods": [str(s.method) for s in comp.template.shapes],
				"shape_bridges": [bool(s.bridge) for s in comp.template.shapes],
				"shape_spike_counts": spike_counts,
				"n_shape_spikes": int(sum(spike_counts)),
				"symbol_slot_counts": [int(x) for x in motif_counts.tolist()],
				"symbol_sample_counts": [int(x * motif_width) for x in motif_counts.tolist()] if motif_width > 0 else None,
				"shape_specs": [
					{
						"values": [float(v) for v in s.values], "scale": float(s.scale),
						"offset": float(s.offset), "method": str(s.method), "bridge": bool(s.bridge),
						"spike_meta": s.spike_meta,
					} for s in comp.template.shapes
				],
			})
		elif isinstance(comp.template, CanonicalWaveTemplate):
			comp_meta.update({
				"waveform": str(comp.template.waveform),
				"amplitude": float(comp.template.amplitude),
				"bias": float(comp.template.bias),
				"duty": float(comp.template.duty),
			})
		return comp_meta

	# ------------------------------------------------------------------
	# Sampling helpers
	# ------------------------------------------------------------------

	@staticmethod
	def _structural_slot_count_candidates(
		kind: str, config: "GeneratorConfig",
	) -> List[int]:
		"""Return legal equal-slot counts for a grid-aligned structural template."""
		if kind == "slot":
			lo_cfg, hi_cfg = config.schedule_slot_n_slots_range
			lo = max(2, int(lo_cfg))
			hi = max(lo, int(hi_cfg))
			return list(range(lo, hi + 1))

		if kind in ("motif_slot", "motif"):
			lo_cfg, hi_cfg = config.schedule_motif_n_slots_range
			min_frac = max(float(config.schedule_motif_min_slot_frac_of_period), 1e-6)
			max_frac = max(float(config.schedule_motif_max_slot_frac_of_period), min_frac)
			lo = max(2, int(lo_cfg), int(np.ceil(1.0 / max_frac)))
			hi = min(int(hi_cfg), int(np.floor(1.0 / min_frac)))
			return list(range(lo, hi + 1)) if hi >= lo else []

		return []

	def _grid_align_structural_period(
		self,
		target_period: float,
		T: int,
		C: int,
		kind: str,
		config: "GeneratorConfig",
		rng: np.random.Generator,
		*,
		preferred_n_slots: Optional[int] = None,
	) -> dict:
		"""Map a structural period onto the observation grid by construction.

		For SlotTemplate and MotifSlotTemplate, the sampled period is exactly
		``n_slots * slot_width`` with integer ``slot_width``.  This removes the
		accidental categorical aliasing caused by fractional samples per slot.
		The pre-grid continuous/coupled period is retained as metadata so the
		realized change is auditable.
		"""
		if kind not in ("slot", "motif_slot", "motif"):
			raise ValueError(f"grid alignment is only defined for slot/motif templates, got {kind!r}")
		if not np.isfinite(target_period) or float(target_period) <= 0.0:
			raise ValueError(f"target_period must be finite and positive, got {target_period!r}")

		min_width = (
			max(1, int(config.schedule_slot_min_samples_per_slot))
			if kind == "slot"
			else max(1, int(config.schedule_motif_min_samples_per_slot))
		)
		n_candidates = self._structural_slot_count_candidates(kind, config)
		if preferred_n_slots is not None:
			pref = int(preferred_n_slots)
			n_candidates = [pref] if pref in n_candidates else []
		if not n_candidates:
			raise ValueError(f"No legal slot counts for grid-aligned {kind} template")

		# Preserve the requested period distribution as closely as the grid and
		# minimum-resolution constraint allow.  For every legal slot count, snap
		# its width to the nearest feasible integer and score the resulting period
		# in log space.  Randomize only among candidates within ~5% multiplicative
		# error of the best score so resolution does not create huge period shifts.
		feasible: List[Tuple[float, int, int, float]] = []
		context_len = max(float(C), 1.0)
		min_visible = (
			float(config.schedule_motif_min_visible_cycles)
			if kind in ("motif_slot", "motif")
			else float(config.schedule_generic_min_visible_cycles)
		)
		max_period = min(float(T), context_len / max(min_visible, 1e-12))
		for n_slots in n_candidates:
			max_width = int(np.floor(max_period / max(n_slots, 1)))
			if max_width < min_width:
				continue
			target_width = int(round(float(target_period) / max(n_slots, 1)))
			slot_width = int(np.clip(target_width, min_width, max_width))
			period = float(n_slots * slot_width)
			if not self._period_is_valid(period, T, C, kind, config):
				continue
			score = abs(float(np.log(max(period, 1e-12) / max(float(target_period), 1e-12))))
			feasible.append((score, int(n_slots), int(slot_width), period))

		if not feasible:
			raise ValueError(
				f"No feasible grid-aligned {kind} period with minimum slot width {min_width}"
			)

		best = min(item[0] for item in feasible)
		near = [item for item in feasible if item[0] <= best + float(np.log(1.05))]
		_score, n_slots, slot_width, period = near[int(rng.integers(0, len(near)))]
		if not self._period_is_valid(period, T, C, kind, config):
			raise RuntimeError(
				"Internal grid-alignment error: constructed structural period failed validity check"
			)

		return {
			"grid_aligned": True,
			"n_slots": int(n_slots),
			"slot_width": int(slot_width),
			"period": float(period),
			"target_period_before_grid": float(target_period),
			"period_snap_relative_error": float((period - float(target_period)) / max(abs(float(target_period)), 1e-12)),
			"min_samples_per_slot": int(min_width),
		}

	def _sample_components(
			self,
			T: int,
			C: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			seasonal_periods: Optional[List[float]] = None,
	) -> List[LatentCalendarBasis]:
		"""Sample latent phase-grammar components for this series.

        Optional coupling to seasonal periods uses sampled ratios rather than
        fixed divisor sets. Coupling can create subcycles or supercycles when
        the candidate satisfies the same visibility checks as independent
        sampling.
        """
		n = int(rng.integers(*config.schedule_n_components_range, endpoint=True))
		components: List[LatentCalendarBasis] = []
		coupling_prob = float(config.schedule_period_coupling_prob)
		seasonal_periods = [float(p) for p in (seasonal_periods or []) if np.isfinite(p) and p >= 2.0]

		for _ in range(n):
			kind = _weighted_choice(config.schedule_template_type_weights, rng)

			coupled_to: Optional[float] = None
			coupling_source: Optional[str] = None
			coupled_to_basis_index: Optional[int] = None
			coupled_ratio: Optional[float] = None
			coupled_ratio_requested: Optional[float] = None
			coupling_mode: Optional[str] = None
			coupling_ratio_mode: Optional[str] = None
			period: Optional[float] = None
			motif_prior: Optional[dict] = None
			grid_prior: Optional[dict] = None
			coupling_grid_rejections = 0

			if (kind == "event_mix"
					and getattr(config, "schedule_event_period_steps_range", None) is not None):
				p_lo, p_hi = getattr(config, "schedule_event_period_steps_range")
				p_lo = max(2, int(p_lo))
				p_hi = max(p_lo, int(p_hi))
				for _period_attempt in range(20):
					candidate = float(_inclusive_int(rng, (p_lo, p_hi)))
					if self._period_is_valid(candidate, T, C, kind, config):
						period = candidate
						break

			if (kind in ("motif_slot", "motif")
					and float(getattr(config, "schedule_calendar_motif_prob", 0.0)) > 0.0
					and rng.random() < float(getattr(config, "schedule_calendar_motif_prob", 0.0))):
				motif_prior = self._sample_calendar_motif(T, C, config, rng)
				if motif_prior is not None:
					period = float(motif_prior["period"])

			available_sources: List[str] = []
			if components:
				available_sources.append("latent_basis")
			if seasonal_periods:
				available_sources.append("seasonal")
			if (period is None and available_sources and coupling_prob > 0.0
					and rng.random() < coupling_prob):
				max_attempts = max(1, int(config.schedule_period_max_coupling_attempts))
				for _attempt in range(max_attempts):
					source_weights = {
						s: float(config.schedule_coupling_source_weights.get(s, 0.0))
						for s in available_sources
					}
					source = str(_weighted_choice(source_weights, rng))
					parent_basis_index: Optional[int] = None
					if source == "latent_basis":
						parent_basis_index = int(rng.integers(0, len(components)))
						P_parent = float(components[parent_basis_index].period)
					else:
						P_parent = float(seasonal_periods[int(rng.integers(0, len(seasonal_periods)))])

					ratio, ratio_mode = self._sample_period_ratio(config, rng)
					direction = _weighted_choice(config.schedule_period_coupling_direction_weights, rng)
					candidate = P_parent / ratio if direction == "subcycle" else P_parent * ratio

					is_exact = str(ratio_mode).endswith("_exact")
					if is_exact:
						from fractions import Fraction
						frac = Fraction(float(ratio)).limit_denominator(10000)
						joint = (float(frac.denominator) * P_parent if direction == "subcycle"
								 else float(frac.numerator) * P_parent)
						joint_cap = float(config.schedule_commensurate_max_joint_period_frac_of_context) * float(C)
						if joint > joint_cap + 1e-9:
							continue

					# Exact structural relationships must survive discrete realization exactly.
					is_structural = kind in ("slot", "motif_slot", "motif", "piecewise", "event_mix")
					if is_structural and is_exact and abs(candidate - round(candidate)) > 1e-9:
						continue
					if not self._period_is_valid(candidate, T, C, kind, config):
						continue

					candidate_grid: Optional[dict] = None
					if kind in ("slot", "motif_slot", "motif"):
						candidate_grid = self._grid_align_structural_period(float(candidate), T, C, kind, config, rng)
						snap = abs(float(candidate_grid["period_snap_relative_error"]))
						max_snap = float(config.schedule_structural_period_max_grid_snap_rel)
						if snap > max_snap or (is_exact and snap > 1e-12):
							coupling_grid_rejections += 1
							continue
						candidate = float(candidate_grid["period"])
					elif kind == "piecewise":
						min_period = max(2, int(config.schedule_piecewise_n_blocks_range[0])) * max(1, int(config.schedule_piecewise_min_block_samples))
						proposed = float(candidate)
						realized = float(max(min_period, int(round(proposed))))
						if not self._period_is_valid(realized, T, C, kind, config):
							coupling_grid_rejections += 1
							continue
						candidate_grid = {
							"grid_aligned": True,
							"period": realized,
							"target_period_before_grid": proposed,
							"period_snap_relative_error": float((realized - proposed) / max(abs(proposed), 1e-12)),
							"min_samples_per_block": int(config.schedule_piecewise_min_block_samples),
						}
						snap = abs(float(candidate_grid["period_snap_relative_error"]))
						max_snap = float(config.schedule_structural_period_max_grid_snap_rel)
						if snap > max_snap or (is_exact and snap > 1e-12):
							coupling_grid_rejections += 1
							continue
						candidate = realized
					elif kind == "event_mix":
						min_period = max(2, int(config.schedule_event_min_width_samples) + 1)
						proposed = float(candidate)
						if proposed < float(min_period):
							realized = float(min_period)
						else:
							realized = float(int(round(proposed)))
						if not self._period_is_valid(realized, T, C, kind, config):
							coupling_grid_rejections += 1
							continue
						candidate_grid = {
							"grid_aligned": True,
							"period": realized,
							"target_period_before_grid": proposed,
							"period_snap_relative_error": float((realized - proposed) / max(abs(proposed), 1e-12)),
							"min_event_width_samples": int(config.schedule_event_min_width_samples),
						}
						snap = abs(float(candidate_grid["period_snap_relative_error"]))
						max_snap = float(config.schedule_structural_period_max_grid_snap_rel)
						if snap > max_snap or (is_exact and snap > 1e-12):
							coupling_grid_rejections += 1
							continue
						candidate = realized

					period = float(candidate)
					grid_prior = candidate_grid
					coupled_to = P_parent
					coupling_source = source
					coupled_to_basis_index = parent_basis_index
					coupled_ratio = float(ratio)
					coupled_ratio_requested = float(ratio)
					coupling_mode = str(direction)
					coupling_ratio_mode = str(ratio_mode)
					break

			if period is None:
				if kind in ("motif_slot", "motif"):
					period = self._sample_motif_period(T, C, config, rng)
				elif kind == "slot":
					period = self._sample_grid_slot_target_period(T, C, config, rng)
				elif kind == "piecewise":
					min_blocks = max(2, int(config.schedule_piecewise_n_blocks_range[0]))
					min_period = min_blocks * max(1, int(config.schedule_piecewise_min_block_samples))
					max_period = int(np.floor(min(float(T), float(C) / max(float(config.schedule_generic_min_visible_cycles), 1e-12))))
					if max_period < min_period:
						raise ValueError("PiecewiseTemplate has no feasible grid-aligned period support")
					period = float(_inclusive_int(rng, (min_period, max_period)))
				elif kind == "event_mix":
					min_period = max(2, int(config.schedule_event_min_width_samples) + 1)
					max_period = int(np.floor(min(float(T), float(C) / max(float(config.schedule_generic_min_visible_cycles), 1e-12))))
					if max_period < min_period:
						raise ValueError("EventMixTemplate has no feasible grid-aligned period support")
					period = float(_inclusive_int(rng, (min_period, max_period)))
				else:
					period = self._sample_generic_period(T, C, rng, config=config)

			# Equal-slot structural grammars live on the observation grid.  Keep the
			# continuous/coupled proposal only as a target, then realize an integer
			# number of samples per slot. Calendar archetypes already supply their
			# slot count/width, but are normalized here as well for one invariant.
			if kind in ("slot", "motif_slot", "motif"):
				if motif_prior is not None:
					n_slots = int(motif_prior["n_slots"])
					slot_width = max(1, int(motif_prior["slot_width"]))
					grid_prior = {
						"grid_aligned": True,
						"n_slots": n_slots,
						"slot_width": slot_width,
						"period": float(n_slots * slot_width),
						"target_period_before_grid": float(period),
						"period_snap_relative_error": float((n_slots * slot_width - float(period)) / max(abs(float(period)), 1e-12)),
						"min_samples_per_slot": int(config.schedule_motif_min_samples_per_slot),
					}
				elif grid_prior is None:
					grid_prior = self._grid_align_structural_period(
						float(period), T, C, kind, config, rng,
					)
				period = float(grid_prior["period"])
				if coupled_to is not None and coupling_mode is not None:
					if coupling_mode == "subcycle":
						coupled_ratio = float(coupled_to / max(period, 1e-12))
					else:
						coupled_ratio = float(period / max(coupled_to, 1e-12))

			if kind == "piecewise":
				min_period = max(2, int(config.schedule_piecewise_n_blocks_range[0])) * max(1, int(config.schedule_piecewise_min_block_samples))
				proposed = float(period)
				period = float(max(min_period, int(round(proposed))))
				if not self._period_is_valid(period, T, C, kind, config):
					raise ValueError(f"No valid grid-aligned PiecewiseTemplate period near {proposed}")
				grid_prior = {
					"grid_aligned": True,
					"period": float(period),
					"target_period_before_grid": proposed,
					"period_snap_relative_error": float((period - proposed) / max(abs(proposed), 1e-12)),
					"min_samples_per_block": int(config.schedule_piecewise_min_block_samples),
				}
				if coupled_to is not None and coupling_mode is not None:
					if abs(float(grid_prior["period_snap_relative_error"])) > float(config.schedule_structural_period_max_grid_snap_rel):
						# Defensive fallback: an unrepresentable coupled proposal must not be
						# relabeled independent while retaining the distorted period. Draw a
						# fresh independent feasible period instead.
						max_period = int(np.floor(min(float(T), float(C) / max(float(config.schedule_generic_min_visible_cycles), 1e-12))))
						if max_period < min_period:
							raise ValueError("PiecewiseTemplate has no feasible independent fallback period")
						period = float(_inclusive_int(rng, (min_period, max_period)))
						grid_prior = {
							"grid_aligned": True,
							"period": period,
							"target_period_before_grid": period,
							"period_snap_relative_error": 0.0,
							"min_samples_per_block": int(config.schedule_piecewise_min_block_samples),
						}
						coupled_to = None
						coupled_ratio = None
						coupled_ratio_requested = None
						coupling_mode = None
						coupling_ratio_mode = None
						coupling_source = None
						coupled_to_basis_index = None
					else:
						if coupling_mode == "subcycle":
							coupled_ratio = float(coupled_to / max(period, 1e-12))
						else:
							coupled_ratio = float(period / max(coupled_to, 1e-12))

			if kind == "event_mix":
				min_period = max(2, int(config.schedule_event_min_width_samples) + 1)
				proposed = float(period)
				period = float(max(min_period, int(round(proposed))))
				if not self._period_is_valid(period, T, C, kind, config):
					raise ValueError(f"No valid grid-aligned EventMixTemplate period near {proposed}")
				grid_prior = {
					"grid_aligned": True,
					"period": float(period),
					"target_period_before_grid": proposed,
					"period_snap_relative_error": float((period - proposed) / max(abs(proposed), 1e-12)),
					"min_event_width_samples": int(config.schedule_event_min_width_samples),
				}
				if coupled_to is not None and coupling_mode is not None:
					if abs(float(grid_prior["period_snap_relative_error"])) > float(config.schedule_structural_period_max_grid_snap_rel):
						# Same defensive policy as PiecewiseTemplate: discard both the
						# relationship and its distorted proposal, then resample independently.
						max_period = int(np.floor(min(float(T), float(C) / max(float(config.schedule_generic_min_visible_cycles), 1e-12))))
						if max_period < min_period:
							raise ValueError("EventMixTemplate has no feasible independent fallback period")
						period = float(_inclusive_int(rng, (min_period, max_period)))
						grid_prior = {
							"grid_aligned": True,
							"period": period,
							"target_period_before_grid": period,
							"period_snap_relative_error": 0.0,
							"min_event_width_samples": int(config.schedule_event_min_width_samples),
						}
						coupled_to = None
						coupled_ratio = None
						coupled_ratio_requested = None
						coupling_mode = None
						coupling_ratio_mode = None
						coupling_source = None
						coupled_to_basis_index = None
					else:
						if coupling_mode == "subcycle":
							coupled_ratio = float(coupled_to / max(period, 1e-12))
						else:
							coupled_ratio = float(period / max(coupled_to, 1e-12))

			phase_offset = rng.uniform(0.0, period)
			lo, hi = config.schedule_strength_log_range
			lo = max(float(lo), 1e-6)
			hi = max(float(hi), lo * (1.0 + 1e-6))
			strength = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
			template = self._sample_template(
				kind, period, config, rng, motif_prior=motif_prior, grid_prior=grid_prior,
				T=T, context_length=C, phase_offset=phase_offset,
			)
			comp = LatentCalendarBasis(
				period=period,
				template=template,
				phase_offset=phase_offset,
				strength=strength,
			)

			comp._coupled_to = coupled_to  # type: ignore[attr-defined]
			comp._coupling_source = coupling_source  # type: ignore[attr-defined]
			comp._coupled_to_basis_index = coupled_to_basis_index  # type: ignore[attr-defined]
			comp._coupled_ratio = coupled_ratio  # type: ignore[attr-defined]
			comp._coupled_ratio_requested = coupled_ratio_requested  # type: ignore[attr-defined]
			comp._coupling_mode = coupling_mode  # type: ignore[attr-defined]
			comp._coupling_ratio_mode = coupling_ratio_mode  # type: ignore[attr-defined]
			if coupling_ratio_mode is None:
				comp._relationship_class = "independent"  # type: ignore[attr-defined]
			elif str(coupling_ratio_mode).endswith("_exact"):
				comp._relationship_class = "commensurate_exact"  # type: ignore[attr-defined]
			else:
				comp._relationship_class = "jittered_ratio"  # type: ignore[attr-defined]
			comp._grid_prior = grid_prior  # type: ignore[attr-defined]
			comp._coupling_grid_rejections = int(coupling_grid_rejections)  # type: ignore[attr-defined]

			self._maybe_attach_cycle_state_process(comp, kind, T, config, rng)
			components.append(comp)
		return components

	@staticmethod
	def _sample_period_ratio(
			config: "GeneratorConfig", rng: np.random.Generator,
	) -> Tuple[float, str]:
		"""Sample a period ratio with explicit exact-vs-jittered semantics.

		``integer`` and ``rational`` return exact sampled ratios with no lognormal
		jitter. ``log_uniform`` is the intentionally non-commensurate/jittered
		branch and may receive ``schedule_period_ratio_jitter_sigma``.
		"""
		mode = str(_weighted_choice(config.schedule_period_ratio_mode_weights, rng))
		if mode == "integer":
			lo, hi = config.schedule_period_integer_ratio_range
			ratio = float(_inclusive_int(rng, (max(2, int(lo)), max(2, int(hi)))))
			return ratio, "integer_exact"
		if mode == "rational":
			nlo, nhi = config.schedule_period_rational_num_range
			dlo, dhi = config.schedule_period_rational_den_range
			num = int(_inclusive_int(rng, (max(1, int(nlo)), max(1, int(nhi)))))
			den = int(_inclusive_int(rng, (max(1, int(dlo)), max(1, int(dhi)))))
			from math import gcd
			g = gcd(num, den)
			num //= g; den //= g
			ratio = float(num) / float(den)
			if ratio < 1.0:
				ratio = 1.0 / max(ratio, 1e-12)
			return ratio, "rational_exact"

		lo, hi = config.schedule_period_ratio_range
		lo = max(float(lo), 1.0001)
		hi = max(float(hi), lo * (1.0 + 1e-6))
		ratio = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		sigma = max(0.0, float(config.schedule_period_ratio_jitter_sigma))
		if sigma > 0.0:
			ratio *= float(np.exp(rng.normal(0.0, sigma)))
		ratio = float(np.clip(ratio, lo, hi))
		return ratio, ("log_uniform_jittered" if sigma > 0.0 else "log_uniform")

	def _maybe_attach_cycle_state_process(
			self,
			comp: LatentCalendarBasis,
			kind: str,
			T: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> None:
		"""Optionally attach a cycle-level template-switching process.

        This is the explicit phase-grammar rupture mechanism: the rendered
        template can change only at latent cycle boundaries, teaching that
        repeated structure can persist and then break without date semantics.
        """
		if not (config.schedule_cycle_state_enabled
				and float(config.schedule_cycle_state_prob) > 0.0
				and rng.random() < float(config.schedule_cycle_state_prob)):
			return

		t_arr = np.arange(T, dtype=float)
		cycle_idx = np.floor((t_arr + comp.phase_offset) / comp.period).astype(int)
		cycles = np.unique(cycle_idx)
		if len(cycles) < 3:
			return

		lo, hi = config.schedule_cycle_state_n_states_range
		n_states = _inclusive_int(rng, (max(2, int(lo)), max(2, int(hi))))
		n_states = int(min(n_states, len(cycles)))
		grid_prior = getattr(comp, "_grid_prior", None)
		templates = [comp.template] + [
			self._sample_template(kind, comp.period, config, rng, grid_prior=grid_prior)
			for _ in range(n_states - 1)
		]

		d_lo, d_hi = config.schedule_cycle_state_dwell_cycles_range
		d_lo = max(1, int(d_lo))
		d_hi = max(d_lo, int(d_hi))
		states: List[int] = []
		current = int(rng.integers(0, n_states))
		while len(states) < len(cycles):
			dwell = _inclusive_int(rng, (d_lo, d_hi))
			states.extend([current] * dwell)
			if n_states > 1:
				choices = [j for j in range(n_states) if j != current]
				current = int(rng.choice(choices))
		states = states[:len(cycles)]

		comp._state_templates = templates  # type: ignore[attr-defined]
		comp._cycle_state_min = int(cycles[0])  # type: ignore[attr-defined]
		comp._cycle_states = states  # type: ignore[attr-defined]

	@staticmethod
	def _period_is_valid(
			period: float, T: int, C: int, kind: str, config: "GeneratorConfig",
	) -> bool:
		"""Cheap visibility & slot-width check used by period coupling.

        Mirrors the constraints inside _sample_generic_period and
        _sample_motif_period so that a coupled candidate period that
        would otherwise be rejected by those samplers is rejected
        before being committed to a component. Visibility is measured
        against the forecast context length C, because a univariate
        model must infer latent phase from the observed context alone.
        """
		if not np.isfinite(period) or period < 2.0:
			return False
		if period > float(T):
			return False

		context_len = max(float(C), 1.0)
		if kind in ("motif_slot", "motif"):
			# Mirror _sample_motif_period exactly: both the configured P/C support
			# and visible-cycle support constrain coupled candidates. Previously only
			# the weak minimum-visible-cycles floor was checked, allowing coupling to
			# bypass most of the motif prior.
			frac_lo, frac_hi = config.schedule_motif_period_frac_range
			cyc_lo, cyc_hi = config.schedule_motif_visible_cycles_range
			frac_lo, frac_hi = float(frac_lo), float(frac_hi)
			cyc_lo, cyc_hi = float(cyc_lo), float(cyc_hi)
			lo_p = max(2.0, frac_lo * context_len, context_len / max(cyc_hi, 1e-6))
			hi_p = min(frac_hi * context_len, context_len / max(cyc_lo, 1e-6), float(T))
			if hi_p < lo_p:
				# Same fallback as _sample_motif_period for incompatible user ranges.
				lo_p = max(2.0, context_len / max(cyc_hi, 1e-6))
				hi_p = max(lo_p, min(context_len / max(cyc_lo, 1e-6), float(T)))
			if period < lo_p - 1e-9 or period > hi_p + 1e-9:
				return False
			if context_len / period < float(config.schedule_motif_min_visible_cycles):
				return False
			# Motif slot-count feasibility (per _sample_motif_n_slots).
			min_frac = max(float(config.schedule_motif_min_slot_frac_of_period), 1e-6)
			max_frac = max(float(config.schedule_motif_max_slot_frac_of_period), min_frac)
			lo_n = max(2, int(np.ceil(1.0 / max_frac)))
			hi_n = int(np.floor(1.0 / min_frac))
			if hi_n < lo_n:
				return False
		else:
			if context_len / period < float(config.schedule_generic_min_visible_cycles):
				return False
		return True

	def _sample_generic_period(
			self, T: int, C: int, rng: np.random.Generator,
			config: Optional["GeneratorConfig"] = None,
	) -> float:
		"""
        Sample a generic schedule period log-uniformly over [2, min(T, C/min_vis)],
        filtered to C/P >= schedule_generic_min_visible_cycles. Frequency-agnostic
        and shared by non-motif templates. The visibility floor (default 3.0)
        ensures a multi-slot template repeats enough times in the model context
        to be inferable from values alone.
        """
		if config is not None:
			min_vis = float(config.schedule_generic_min_visible_cycles)
		else:
			min_vis = 3.0
		context_len = max(float(C), 3.0)
		hi_period = min(float(T), context_len / max(min_vis, 1e-6))
		hi_period = max(hi_period, 2.0)
		log_lo = np.log(2.0)
		log_hi = np.log(max(hi_period, 2.0001))
		for _ in range(20):
			P = float(np.exp(rng.uniform(log_lo, log_hi)))
			if P >= 2.0 and P <= float(T) and context_len / P >= min_vis:
				return P
		return max(2.0, min(float(T), context_len / max(min_vis * 2.0, 4.0)))

	def _sample_grid_slot_target_period(
			self, T: int, C: int, config: "GeneratorConfig", rng: np.random.Generator,
	) -> float:
		"""Sample the continuous target for SlotTemplate from its feasible grid support.

		The legacy generic sampler started at period 2, which is impossible for an
		equal-slot grammar once every slot must receive several samples. Starting
		at the smallest feasible grid period avoids collapsing a large amount of
		probability mass onto that lower boundary during subsequent snapping.
		"""
		n_slots = self._structural_slot_count_candidates("slot", config)
		if not n_slots:
			raise ValueError("No legal slot counts for SlotTemplate")
		min_width = max(1, int(config.schedule_slot_min_samples_per_slot))
		lo = float(min(n_slots) * min_width)
		context_len = max(float(C), 1.0)
		hi = min(float(T), context_len / max(float(config.schedule_generic_min_visible_cycles), 1e-12))
		if hi < lo:
			raise ValueError(
				f"SlotTemplate grid support is empty: minimum period {lo:g} exceeds maximum {hi:g}"
			)
		if hi <= lo * (1.0 + 1e-12):
			return lo
		return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

	def _sample_motif_period(
			self, T: int, C: int, config: "GeneratorConfig", rng: np.random.Generator,
	) -> float:
		"""
        Sample a motif period from scale-free constraints tied to context length.

        The period is constrained both by P/C and by the number of visible
        cycles C/P, so motif cycles are learnable from the univariate context
        without using absolute period lengths.
        """
		frac_lo, frac_hi = config.schedule_motif_period_frac_range
		cyc_lo, cyc_hi = config.schedule_motif_visible_cycles_range
		T_float = max(float(T), 3.0)
		C_float = max(float(C), 3.0)

		lo = max(2.0, float(frac_lo) * C_float, C_float / max(float(cyc_hi), 1e-6))
		hi = min(float(frac_hi) * C_float, C_float / max(float(cyc_lo), 1e-6), T_float)
		if hi < lo:
			# Fall back to the broad context-visibility range if the user gives
			# incompatible relative motif constraints.
			lo = max(2.0, C_float / max(float(cyc_hi), 1e-6))
			hi = max(lo, min(C_float / max(float(cyc_lo), 1e-6), T_float))

		return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

	@staticmethod
	def _calendar_counts(pattern: str, n_slots: int) -> List[int]:
		"""Return positive symbol counts for a closed-set calendar archetype."""
		if pattern == "workweek_5_2" and n_slots == 7:
			return [5, 2]
		if pattern == "weekend_2_5" and n_slots == 7:
			return [2, 5]
		if pattern == "work_20_8" and n_slots == 28:
			return [20, 8]
		if pattern == "balanced_3":
			base = [n_slots // 3] * 3
			for i in range(n_slots - sum(base)):
				base[i % 3] += 1
			return [max(1, int(c)) for c in base]
		return [max(1, n_slots // 2), max(1, n_slots - max(1, n_slots // 2))]

	def _sample_calendar_motif(
			self,
			T: int,
			C: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> Optional[dict]:
		"""Try a closed-set calendar-archetype motif prior.

		The archetype picks slot count, symbol-count prior, layout prior, and local
		shape overrides. Candidate periods are still validated against the same
		context-visibility and motif slot-width constraints as generic motifs.
		"""
		lo_slots, hi_slots = config.schedule_motif_n_slots_range
		min_frac = max(float(config.schedule_motif_min_slot_frac_of_period), 1e-6)
		max_frac = max(float(config.schedule_motif_max_slot_frac_of_period), min_frac)
		slot_values = tuple(int(v) for v in config.schedule_calendar_slot_width_values if int(v) > 0)
		if not slot_values:
			return None
		for _ in range(20):
			archetype_name = _weighted_choice(config.schedule_calendar_archetype_weights, rng)
			archetype = _CALENDAR_ARCHETYPES.get(str(archetype_name))
			if archetype is None:
				continue
			n_slots = int(archetype["n_slots"])
			if n_slots < int(lo_slots) or n_slots > int(hi_slots):
				continue
			frac = 1.0 / max(n_slots, 1)
			if frac < min_frac or frac > max_frac:
				continue
			min_width = max(1, int(config.schedule_motif_min_samples_per_slot))
			slot_width = max(min_width, int(slot_values[int(rng.integers(0, len(slot_values)))]))
			if (float(config.schedule_calendar_slot_width_jitter_prob) > 0.0
					and rng.random() < float(config.schedule_calendar_slot_width_jitter_prob)):
				slot_width = max(
					min_width,
					int(round(slot_width * float(np.exp(rng.normal(0.0, 0.06))))),
				)
			period = float(n_slots * slot_width)
			if not self._period_is_valid(period, T, C, "motif_slot", config):
				continue
			counts = self._calendar_counts(str(archetype.get("count_pattern", "")), n_slots)
			if sum(counts) != n_slots or any(c <= 0 for c in counts):
				continue
			return {
				"period": period,
				"calendar_archetype": str(archetype_name),
				"slot_width": slot_width,
				"n_slots": n_slots,
				"counts": [int(c) for c in counts],
				"layout_weights": dict(archetype.get("layout_weights", config.schedule_motif_layout_weights)),
				"shape_overrides": dict(archetype.get("shape_overrides", {})),
			}
		return None

	def _sample_template(
			self,
			kind: str,
			period: float,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			motif_prior: Optional[dict] = None,
			grid_prior: Optional[dict] = None,
			T: Optional[int] = None,
			context_length: Optional[int] = None,
			phase_offset: Optional[float] = None,
	) -> Union[SlotTemplate, PiecewiseTemplate, EventMixTemplate, MotifSlotTemplate, CanonicalWaveTemplate]:
		if kind == "slot":
			return self._sample_slot(period, config, rng, grid_prior=grid_prior)
		elif kind == "piecewise":
			return self._sample_piecewise(rng, config=config, period=period)
		elif kind == "event_mix":
			return self._sample_event_mix(
				config, rng, period=period, T=T,
				context_length=context_length, phase_offset=phase_offset,
			)
		elif kind in ("motif_slot", "motif"):
			return self._sample_motif_slot(
				period, config, rng, motif_prior=motif_prior, grid_prior=grid_prior,
			)
		elif kind in ("canonical_wave", "wave"):
			return self._sample_canonical_wave(config, rng)
		else:
			raise ValueError(
				f"Unknown schedule template kind {kind!r}. "
				"Expected slot | piecewise | event_mix | motif_slot | canonical_wave."
			)

	@staticmethod
	def _sample_canonical_wave(
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> CanonicalWaveTemplate:
		"""Sample a conservative canonical waveform template."""
		waveform = str(_weighted_choice(config.schedule_canonical_wave_shape_weights, rng))
		amp_lo, amp_hi = config.schedule_canonical_wave_amplitude_range
		amp_lo = max(float(amp_lo), 1e-6)
		amp_hi = max(float(amp_hi), amp_lo * (1.0 + 1e-6))
		amplitude = float(rng.uniform(amp_lo, amp_hi))
		bias = float(rng.uniform(*config.schedule_canonical_wave_bias_range))
		duty = 0.5
		if waveform == "square":
			d_lo, d_hi = config.schedule_canonical_wave_duty_range
			d_lo = float(np.clip(d_lo, 0.05, 0.95))
			d_hi = float(np.clip(d_hi, 0.05, 0.95))
			if d_lo > d_hi:
				d_lo, d_hi = d_hi, d_lo
			duty = float(rng.uniform(d_lo, d_hi))
		return CanonicalWaveTemplate(
			waveform=waveform, amplitude=amplitude, bias=bias, duty=duty,
		)

	@staticmethod
	def _sample_slot(
			period: float,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			grid_prior: Optional[dict] = None,
	) -> SlotTemplate:
		"""Sample a typed SlotTemplate (item 15).

        Sample n_types from config.schedule_typed_n_types_weights (default
        biased toward 2 — low-cardinality phase symbols are one possible case).
        Each type gets one level shared across all its slots. Sparsity
        controls the probability that a type's level is zero (creating
        binary or sparse-typed patterns like "active-type / off-type").
        Layout grammar is shared with motif templates (item 18).
        """
		# LatentCalendarLayer supplies a grid prior so period = n_slots * slot_width.
		# Direct/backward-compatible calls may omit it and retain legacy slot-count sampling.
		if grid_prior is not None:
			n_slots = int(grid_prior["n_slots"])
			slot_width = int(grid_prior["slot_width"])
		else:
			n_slots_lo, n_slots_hi = config.schedule_slot_n_slots_range
			n_slots = _inclusive_int(rng, (max(2, int(n_slots_lo)), max(2, int(n_slots_hi))))
			slot_width = None

		active_frac_range = getattr(config, "schedule_slot_active_frac_range", None)
		if active_frac_range is not None:
			lo_f, hi_f = active_frac_range
			lo_f = float(np.clip(lo_f, 0.0, 1.0))
			hi_f = float(np.clip(max(hi_f, lo_f), lo_f, 1.0))
			# Quantize the requested duty to an integer number of active slots while
			# respecting the configured duty interval whenever that interval contains
			# at least one realizable slot count. This avoids round() pushing low-duty
			# branches above their configured upper bound.
			min_active = max(1, int(np.ceil(lo_f * n_slots - 1e-12)))
			max_active = min(max(1, n_slots - 1), int(np.floor(hi_f * n_slots + 1e-12)))
			if max_active < min_active:
				# No discrete duty lies inside the requested interval; choose the nearest
				# legal support count and retain requested/realized metadata explicitly.
				mid = 0.5 * (lo_f + hi_f)
				min_active = max_active = int(np.clip(round(mid * n_slots), 1, max(1, n_slots - 1)))
			active_frac = float(rng.uniform(lo_f, hi_f)) if hi_f > lo_f else lo_f
			n_active = int(np.clip(round(active_frac * n_slots), min_active, max_active))
			realized_active_frac = float(n_active / max(n_slots, 1))
			B = float(rng.uniform(*config.schedule_slot_B_range))
			active_symbol = 0
			off_symbol = 1
			# Use the existing layout grammar over two typed counts so the active
			# window may be contiguous, rotated, bursty, or clustered depending
			# on branch settings, but its duty cycle is controlled explicitly.
			layout = _weighted_choice(config.schedule_motif_layout_weights, rng)
			symbols = _layout_typed_symbols([n_active, n_slots - n_active], layout, rng)
			levels = [B, 0.0] if active_symbol == 0 else [0.0, B]
			return SlotTemplate(
				symbols=symbols, levels=levels, layout=str(layout), slot_width=slot_width,
				requested_active_frac=float(active_frac),
				realized_active_frac=float(realized_active_frac),
			)

		max_types = max(2, n_slots)
		n_types = _sample_n_types(
			rng, config.schedule_typed_n_types_weights, max_types,
		)
		n_types = min(n_types, n_slots)  # can't have more types than slots

		# Per-type level. Sparsity decides whether a type is "off" (level 0)
		# or "on" (level ±B). At least one type is on.
		sparsity = float(rng.uniform(*config.schedule_slot_sparsity_range))
		levels: List[float] = []
		any_on = False
		for _ in range(n_types):
			if rng.random() < sparsity:
				# On: ±B by default.  Structure-focused low-duty gates can
				# request positive-only levels so min/max gating keeps the
				# zero baseline outside active windows instead of inverting it.
				B = float(rng.uniform(*config.schedule_slot_B_range))
				sign = 1.0 if bool(getattr(config, "schedule_slot_positive_only", False)) else (-1.0 if rng.random() < 0.5 else 1.0)
				levels.append(sign * B)
				any_on = True
			else:
				levels.append(0.0)
		if not any_on:
			B = float(rng.uniform(*config.schedule_slot_B_range))
			sign = 1.0 if bool(getattr(config, "schedule_slot_positive_only", False)) else (-1.0 if rng.random() < 0.5 else 1.0)
			levels[int(rng.integers(0, n_types))] = sign * B

		counts = _sample_typed_counts(n_slots, n_types, rng)
		layout = _weighted_choice(config.schedule_motif_layout_weights, rng)
		symbols = _layout_typed_symbols(counts, layout, rng)
		return SlotTemplate(
			symbols=symbols, levels=levels, layout=str(layout), slot_width=slot_width,
		)

	@staticmethod
	def _sample_piecewise(
		rng: np.random.Generator,
		config: Optional["GeneratorConfig"] = None,
		period: Optional[float] = None,
	) -> PiecewiseTemplate:
		"""Sample a typed grid-aligned PiecewiseTemplate.

		Production structural draws use integer block lengths that sum exactly to
		the integer basis period. Continuous ``widths`` remain supported only for
		backward-compatible direct construction outside LatentCalendarLayer.
		"""
		if config is None:
			n_blocks = _inclusive_int(rng, (2, 6))
			level_lo, level_hi = -1.5, 1.5
			type_weights: Dict[int, float] = {2: 0.5, 3: 0.3, 4: 0.2}
			layout_weights: Dict[str, float] = {
				"contiguous_blocks": 0.55, "rotated_blocks": 0.20,
				"clustered_runs": 0.15, "random_assignment": 0.10,
			}
			min_block = 1
		else:
			lo, hi = config.schedule_piecewise_n_blocks_range
			level_lo, level_hi = config.schedule_piecewise_level_range
			type_weights = config.schedule_typed_n_types_weights
			layout_weights = config.schedule_motif_layout_weights
			min_block = max(1, int(config.schedule_piecewise_min_block_samples))

		if period is None:
			# Legacy direct sampler: keep continuous widths.
			n_blocks = _inclusive_int(rng, (2, 6)) if config is None else _inclusive_int(
				rng, (max(2, int(config.schedule_piecewise_n_blocks_range[0])),
				      max(2, int(config.schedule_piecewise_n_blocks_range[1])))
			)
			max_types = max(2, n_blocks)
			n_types = min(_sample_n_types(rng, type_weights, max_types), n_blocks)
			levels = [float(rng.uniform(level_lo, level_hi)) for _ in range(n_types)]
			counts = _sample_typed_counts(n_blocks, n_types, rng)
			layout = _weighted_choice(layout_weights, rng)
			symbols = _layout_typed_symbols(counts, layout, rng)
			raw = rng.exponential(scale=1.0, size=n_blocks)
			widths = (raw / raw.sum()).tolist()
			return PiecewiseTemplate(symbols=symbols, levels=levels, widths=widths, layout=str(layout))

		P = int(round(float(period)))
		if abs(float(period) - P) > 1e-9:
			raise ValueError(f"grid-aligned PiecewiseTemplate requires integer period, got {period}")
		if P < 2 * min_block:
			raise ValueError(f"PiecewiseTemplate period {P} is too short for two {min_block}-sample blocks")

		if config is None:
			lo_b, hi_b = 2, min(6, P // min_block)
		else:
			lo_b, hi_b = map(int, config.schedule_piecewise_n_blocks_range)
			lo_b = max(2, lo_b)
			hi_b = max(lo_b, hi_b)
			hi_b = min(hi_b, P // min_block)
		if hi_b < lo_b:
			raise ValueError(
				f"PiecewiseTemplate period {P} cannot support configured block range "
				f"with minimum block width {min_block}"
			)
		n_blocks = _inclusive_int(rng, (lo_b, hi_b))

		max_types = max(2, n_blocks)
		n_types = min(_sample_n_types(rng, type_weights, max_types), n_blocks)
		levels = [float(rng.uniform(level_lo, level_hi)) for _ in range(n_types)]
		counts = _sample_typed_counts(n_blocks, n_types, rng)
		layout = _weighted_choice(layout_weights, rng)
		symbols = _layout_typed_symbols(counts, layout, rng)

		# Reserve the minimum support for each block, then apportion the remaining
		# samples according to an exponential/Dirichlet-like random composition.
		remaining = P - n_blocks * min_block
		lengths = np.full(n_blocks, min_block, dtype=np.int64)
		if remaining > 0:
			raw = rng.exponential(scale=1.0, size=n_blocks)
			probs = raw / raw.sum()
			extras_raw = probs * remaining
			extras = np.floor(extras_raw).astype(np.int64)
			left = int(remaining - int(extras.sum()))
			if left > 0:
				order = np.argsort(-(extras_raw - extras))
				extras[order[:left]] += 1
			lengths += extras
		assert int(lengths.sum()) == P
		return PiecewiseTemplate(
			symbols=symbols, levels=levels, widths=None,
			block_lengths=[int(x) for x in lengths.tolist()], layout=str(layout),
		)

	@staticmethod
	def _sample_event_centers(
			n_events: int, config: "GeneratorConfig", rng: np.random.Generator,
	) -> List[float]:
		"""Sample event centers from a non-grid phase point process."""
		if n_events <= 0:
			return []
		process = _weighted_choice(config.schedule_event_center_process_weights, rng)

		if process == "clustered" and n_events > 1:
			n_clusters = _inclusive_int(rng, (1, min(3, n_events)))
			cluster_centers = rng.random(n_clusters)
			std = float(np.exp(rng.uniform(
				np.log(config.schedule_event_center_cluster_std_range[0]),
				np.log(config.schedule_event_center_cluster_std_range[1]),
			)))
			centers = []
			for i in range(n_events):
				c0 = cluster_centers[int(rng.integers(0, n_clusters))]
				centers.append(float((c0 + rng.normal(0.0, std)) % 1.0))
			return sorted(centers)

		if process == "inhibited" and n_events > 1:
			lo, hi = config.schedule_event_center_min_separation_range
			min_sep = float(rng.uniform(max(0.0, lo), max(lo, hi)))
			# Feasibility: cannot enforce more separation than the circle allows.
			min_sep = min(min_sep, 0.90 / max(n_events, 1))
			centers: List[float] = []
			for _ in range(200):
				c = float(rng.random())
				if all(min(abs(c - x), 1.0 - abs(c - x)) >= min_sep for x in centers):
					centers.append(c)
					if len(centers) == n_events:
						return sorted(centers)
			# Fall through to uniform if rejection cannot fill all events.

		if process == "dirichlet_gaps" and n_events > 1:
			alpha = float(rng.uniform(*config.schedule_event_center_gap_alpha_range))
			gaps = rng.dirichlet(np.full(n_events, max(alpha, 1e-3)))
			start = float(rng.random())
			centers = (start + np.cumsum(np.concatenate(([0.0], gaps[:-1])))) % 1.0
			return sorted(float(c) for c in centers)

		centers = rng.random(n_events)
		return sorted(float(c) for c in centers)

	@staticmethod
	def _sample_event_mix(
			config: "GeneratorConfig",
			rng: np.random.Generator,
			period: Optional[float] = None,
			T: Optional[int] = None,
			context_length: Optional[int] = None,
			phase_offset: Optional[float] = None,
	) -> EventMixTemplate:
		"""Sample a typed EventMixTemplate (item 17).

        Sample n_types from config.schedule_typed_n_types_weights (capped
        at the number of events). Each type gets ONE EventTypeSpec with
        amplitude/width/waveform sampled once. Then event centres are
        sampled by a phase point process and types are assigned to centres
        via the layout grammar shared with motif templates.
        Two events of the same type therefore have IDENTICAL kernels —
        only their phase positions differ.
        """
		n_events = _inclusive_int(rng, config.schedule_event_n_range)
		n_events = max(1, n_events)

		centers_list = LatentCalendarLayer._sample_event_centers(
			n_events, config, rng
		)
		period_steps: Optional[int] = None
		center_steps: Optional[List[int]] = None
		if period is not None:
			period_steps = int(round(float(period)))
			if abs(float(period) - period_steps) > 1e-9:
				raise ValueError(f"grid-aligned EventMixTemplate requires integer period, got {period}")
			center_steps = [int(round(c * period_steps)) % period_steps for c in centers_list]
			centers_list = [float(s) / float(period_steps) for s in center_steps]
		forecast_overlap = False
		forecast_overlap_target_t: Optional[float] = None
		forecast_overlap_phase: Optional[float] = None
		anchor_mode = str(getattr(config, "schedule_event_anchor_mode", "phase_random"))
		if (n_events > 0
				and period is not None
				and T is not None
				and context_length is not None
				and float(getattr(config, "schedule_event_forecast_overlap_prob", 0.0)) > 0.0
				and rng.random() < float(getattr(config, "schedule_event_forecast_overlap_prob", 0.0))):
			H = max(1.0, float(getattr(config, "H", max(1, int(0.125 * int(context_length))))))
			if anchor_mode == "forecast_tail":
				off_lo, off_hi = getattr(config, "schedule_event_tail_peak_offset_range", (-64, -8))
				off_lo, off_hi = int(off_lo), int(off_hi)
				if off_lo > off_hi:
					off_lo, off_hi = off_hi, off_lo
				target_t = float(context_length + _inclusive_int(rng, (off_lo, off_hi)))
			else:
				lo_rel, hi_rel = getattr(config, "schedule_event_forecast_overlap_region", (-0.25, 1.25))
				target_t = float(context_length) + float(rng.uniform(float(lo_rel), float(hi_rel))) * H
			target_t = float(np.clip(target_t, 0.0, max(float(T) - 1.0, 0.0)))
			po = float(phase_offset if phase_offset is not None else 0.0)
			phase = float(((target_t + po) / max(float(period), 1e-6)) % 1.0)
			idx_replace = int(rng.integers(0, n_events))
			if period_steps is not None:
				step = int(round(phase * period_steps)) % period_steps
				if center_steps is None:
					center_steps = [int(round(c * period_steps)) % period_steps for c in centers_list]
				center_steps[idx_replace] = step
				pairs = sorted((int(s), float(s) / float(period_steps)) for s in center_steps)
				center_steps = [s for s, _ in pairs]
				centers_list = [c for _, c in pairs]
				phase = float(step) / float(period_steps)
			else:
				centers_list[idx_replace] = phase
				centers_list = sorted(float(c) for c in centers_list)
			forecast_overlap = True
			forecast_overlap_target_t = target_t
			forecast_overlap_phase = phase

		# Number of distinct event types (small, biased toward few).
		max_types = max(1, n_events)
		n_types = _sample_n_types(
			rng, config.schedule_typed_n_types_weights, max_types,
		)
		n_types = min(n_types, n_events)

		_WAVEFORMS = ["box", "triangle", "half_sine", "gaussian",
					  "exp_decay", "double_exp", "saw"]
		waveform_weights = getattr(config, "schedule_event_waveform_weights", None)
		if waveform_weights:
			waveform_weights = {
				str(k): float(v) for k, v in waveform_weights.items()
				if str(k) in _WAVEFORMS and float(v) > 0.0
			}
			if not waveform_weights:
				waveform_weights = None

		# Sample one EventTypeSpec per type. All occurrences of this type
		# later inherit these parameters exactly.
		type_specs: List[EventTypeSpec] = []
		for _ in range(n_types):
			magnitude = _sample_kernel_amplitude(
				rng,
				use_log=config.schedule_event_use_log_amplitude,
				log_range=config.schedule_event_amplitude_log_range,
				extreme_prob=config.schedule_event_extreme_prob,
				extreme_range=config.schedule_event_extreme_range,
				legacy_range=config.schedule_event_amplitude_range,
			)
			if bool(getattr(config, "schedule_event_positive_only", False)):
				sign = 1.0
			else:
				sign = -1.0 if rng.random() < config.schedule_event_type_negative_prob else 1.0
			amp = sign * magnitude

			width_steps_range = getattr(config, "schedule_event_width_steps_range", None)
			min_width_steps = max(1, int(config.schedule_event_min_width_samples))
			if period_steps is not None:
				if width_steps_range is not None:
					w_lo, w_hi = width_steps_range
					w_lo = max(min_width_steps, int(w_lo))
					w_hi = max(w_lo, int(w_hi))
					base_steps = _inclusive_int(rng, (w_lo, w_hi))
				else:
					frac = float(rng.uniform(*config.schedule_event_width_range))
					base_steps = max(min_width_steps, int(round(frac * period_steps)))
				coupled_frac = _apply_width_amp_coupling(
					float(base_steps) / float(period_steps), magnitude,
					config.schedule_event_width_amp_coupling,
				)
				width_steps = int(round(coupled_frac * period_steps))
				width_steps = int(np.clip(width_steps, min_width_steps, max(min_width_steps, int(np.floor(0.49 * period_steps)))))
				width = float(width_steps) / float(period_steps)
			else:
				width_base = rng.uniform(*config.schedule_event_width_range)
				width = _apply_width_amp_coupling(width_base, magnitude, config.schedule_event_width_amp_coupling)
				width = float(min(max(width, 1e-4), 0.49))
				width_steps = None

			if rng.random() < config.schedule_event_type_mix_prob:
				if waveform_weights:
					keys = list(waveform_weights.keys())
					if len(keys) >= 2:
						probs = np.array([waveform_weights[k] for k in keys], dtype=float)
						probs = probs / probs.sum()
						wf1, wf2 = rng.choice(keys, size=2, replace=False, p=probs).tolist()
					else:
						wf1 = wf2 = keys[0]
				else:
					wf1, wf2 = rng.choice(_WAVEFORMS, size=2, replace=False).tolist()
				w1 = float(rng.uniform(0.3, 0.7))
				mix = {str(wf1): w1, str(wf2): 1.0 - w1}
				type_specs.append(EventTypeSpec(
					amplitude=float(amp), width=width,
					waveform="box", mix=mix, width_steps=width_steps,
				))
			else:
				wf = str(_weighted_choice(waveform_weights, rng) if waveform_weights else rng.choice(_WAVEFORMS))
				type_specs.append(EventTypeSpec(
					amplitude=float(amp), width=width,
					waveform=wf, mix=None, width_steps=width_steps,
				))

		counts = _sample_typed_counts(n_events, n_types, rng)
		layout = _weighted_choice(config.schedule_motif_layout_weights, rng)
		types = _layout_typed_symbols(counts, layout, rng)

		return EventMixTemplate(
			centers=centers_list,
			types=types,
			type_specs=type_specs,
			center_steps=center_steps,
			layout=str(layout),
			forecast_overlap=bool(forecast_overlap),
			forecast_overlap_target_t=forecast_overlap_target_t,
			forecast_overlap_phase=forecast_overlap_phase,
		)

	@staticmethod
	def _sample_motif_slot(
			period: float,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			motif_prior: Optional[dict] = None,
			grid_prior: Optional[dict] = None,
	) -> MotifSlotTemplate:
		"""Sample a symbolic motif grammar over equal-width slots."""
		if motif_prior is not None and "counts" in motif_prior:
			n_slots = int(motif_prior["n_slots"])
			counts = [int(c) for c in motif_prior["counts"]]
			n_shapes = len(counts)
			layout_weights = dict(motif_prior.get("layout_weights", config.schedule_motif_layout_weights))
			shape_overrides = dict(motif_prior.get("shape_overrides", {}))
		else:
			if grid_prior is not None:
				n_slots = int(grid_prior["n_slots"])
			else:
				n_slots = LatentCalendarLayer._sample_motif_n_slots(
					period, config, rng
				)
			max_shapes = max(2, min(n_slots, max(config.schedule_typed_n_types_weights.keys())))
			if rng.random() < config.schedule_motif_three_shape_prob and max_shapes >= 3:
				n_shapes = _sample_n_types(
					rng, config.schedule_typed_n_types_weights, max_shapes
				)
				n_shapes = max(3, min(n_shapes, max_shapes))
			else:
				n_shapes = min(2, n_slots)
			counts = LatentCalendarLayer._sample_motif_counts(
				n_slots, n_shapes, config, rng
			)
			layout_weights = config.schedule_motif_layout_weights
			shape_overrides = {}

		layout = _weighted_choice(layout_weights, rng)
		symbols = LatentCalendarLayer._layout_motif_symbols(
			counts, layout, rng
		)

		if grid_prior is not None:
			shape_len = max(2, int(grid_prior["slot_width"]))
		else:
			shape_len = max(2, int(round(float(period) / max(n_slots, 1))))
		shape_method_weights = shape_overrides.get(
			"schedule_motif_shape_method_weights",
			config.schedule_motif_shape_method_weights,
		)
		shape_bridge_prob = float(shape_overrides.get(
			"schedule_motif_shape_bridge_prob",
			config.schedule_motif_shape_bridge_prob,
		))
		shape_method_mode = str(shape_overrides.get(
			"schedule_motif_shape_method_mode",
			config.schedule_motif_shape_method_mode,
		))
		shape_segment_method_weights = shape_overrides.get(
			"schedule_motif_shape_segment_method_weights",
			config.schedule_motif_shape_segment_method_weights,
		)

		shapes: List[MotifShapeSpec] = []
		all_distinct = True
		for _ in range(n_shapes):
			scale = LatentCalendarLayer._sample_positive_ratio(
				config.schedule_motif_symbol_scale_ratio_range, rng
			)
			if rng.random() < config.schedule_motif_symbol_negative_scale_prob:
				scale = -scale

			values, distinct_ok, shape_meta = LatentCalendarLayer._sample_distinct_motif_shape(
				shape_len, shapes, config, rng,
				shape_method_weights=shape_method_weights,
				bridge_prob=shape_bridge_prob,
				method_mode=shape_method_mode,
				segment_method_weights=shape_segment_method_weights,
				symbol_scale=float(scale),
			)
			if not distinct_ok:
				all_distinct = False

			offset = rng.uniform(
				*config.schedule_motif_symbol_offset_ratio_range
			) * abs(scale)

			shapes.append(MotifShapeSpec(
				values=values.astype(float).tolist(),
				scale=float(scale),
				offset=float(offset),
				method=str(shape_meta.get("method", "unknown")),
				bridge=bool(shape_meta.get("bridge", True)),
				spike_meta=shape_meta.get("spike_meta"),
			))

		# Optional explicit zero-valued motif symbol for structural zero-state
		# recurrence.  This is a morphology/phase-grammar feature, not the
		# removed IntermittencyLayer.  It gives motifs exact support boundaries
		# while preserving the active symbols as ordinary sampled sub-shapes.
		zero_prob = float(getattr(config, "schedule_zero_symbol_prob", 0.0))
		if shapes and zero_prob > 0.0 and rng.random() < zero_prob:
			min_slots = max(1, int(getattr(config, "schedule_zero_symbol_min_slots", 1)))
			max_frac = float(np.clip(getattr(config, "schedule_zero_symbol_max_frac", 0.50), 0.0, 1.0))
			counts_by_symbol = np.bincount(np.asarray(symbols, dtype=int), minlength=len(shapes))
			eligible = [
				i for i, c in enumerate(counts_by_symbol.tolist())
				if int(c) >= min_slots and (float(c) / max(len(symbols), 1)) <= max_frac
			]
			if not eligible:
				eligible = [int(np.argmin(counts_by_symbol))]
			zero_sym = int(eligible[int(rng.integers(0, len(eligible)))])
			zero_len = max(2, shape_len)
			shapes[zero_sym] = MotifShapeSpec(
				values=np.zeros(zero_len, dtype=float).tolist(),
				scale=1.0,
				offset=0.0,
				method="zero_symbol",
				bridge=True,
				spike_meta=[{
					"kind": "structural_zero_symbol",
					"symbol": zero_sym,
					"slot_count": int(counts_by_symbol[zero_sym]),
					"transition": str(getattr(config, "schedule_zero_transition", "hard")),
				}],
			)

		return MotifSlotTemplate(
			symbols=symbols,
			shapes=shapes,
			layout=str(layout),
			counts=[int(c) for c in counts],
			distinctness_ok=bool(all_distinct),
			calendar_archetype=(None if motif_prior is None else motif_prior.get("calendar_archetype")),
			slot_width=(
				int(grid_prior["slot_width"]) if grid_prior is not None
				else (None if motif_prior is None else motif_prior.get("slot_width"))
			),
		)

	@staticmethod
	def _sample_motif_n_slots(
			period: float,
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> int:
		"""Sample N slots subject to relative slot-width constraints."""
		lo_cfg, hi_cfg = config.schedule_motif_n_slots_range
		min_frac = max(float(config.schedule_motif_min_slot_frac_of_period), 1e-6)
		max_frac = max(float(config.schedule_motif_max_slot_frac_of_period), min_frac)

		lo = max(2, int(lo_cfg), int(np.ceil(1.0 / max_frac)))
		hi = min(int(hi_cfg), int(np.floor(1.0 / min_frac)))

		if hi < lo:
			lo = hi = max(2, lo)
		return _inclusive_int(rng, (lo, hi))

	@staticmethod
	def _sample_motif_counts(
			n_slots: int,
			n_shapes: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
	) -> List[int]:
		"""Sample positive symbol counts for a variable-cardinality motif."""
		n_shapes = int(max(1, min(n_shapes, n_slots)))
		if n_shapes <= 1:
			return [int(n_slots)]

		if n_slots <= n_shapes:
			return [1 for _ in range(n_slots)]

		if n_shapes == 2:
			if rng.random() < config.schedule_motif_balanced_prob:
				lo = max(1, int(np.floor(0.30 * n_slots)))
				hi = min(n_slots - 1, int(np.ceil(0.70 * n_slots)))
				k = _inclusive_int(rng, (lo, hi))
				counts = [k, n_slots - k]
			else:
				lo_f, hi_f = config.schedule_motif_majority_frac_range
				frac = rng.uniform(lo_f, hi_f)
				majority = int(np.clip(round(frac * n_slots), 1, n_slots - 1))
				counts = [majority, n_slots - majority]
			if rng.random() < 0.5:
				counts = counts[::-1]
			return [int(c) for c in counts]

		# n_shapes >= 3: optional majority symbol, then distribute residual
		# across the remaining symbols; otherwise use a symmetric Dirichlet.
		if rng.random() < config.schedule_motif_three_shape_majority_bias_prob:
			lo_f, hi_f = config.schedule_motif_majority_frac_range
			majority = int(np.clip(
				round(rng.uniform(lo_f, hi_f) * n_slots),
				1,
				n_slots - (n_shapes - 1),
			))
			residual = n_slots - majority
			probs = rng.dirichlet(np.ones(n_shapes - 1))
			raw = rng.multinomial(residual - (n_shapes - 1), probs)
			counts = [majority] + (raw + 1).astype(int).tolist()
			rng.shuffle(counts)
			return [int(c) for c in counts]

		alpha = rng.uniform(*config.schedule_motif_three_shape_alpha_range)
		probs = rng.dirichlet(np.full(n_shapes, max(alpha, 1e-3)))
		raw = rng.multinomial(n_slots - n_shapes, probs)
		counts = (raw + 1).astype(int).tolist()
		return [int(c) for c in counts]

	@staticmethod
	def _layout_motif_symbols(
			counts: List[int],
			layout: str,
			rng: np.random.Generator,
	) -> List[int]:
		"""Arrange symbol counts into a slot assignment with a sampled grammar.

        Delegates to the free function _layout_typed_symbols (item 18).
        Retained for backward compatibility with any external callers.
        """
		return _layout_typed_symbols(counts, layout, rng)

	@staticmethod
	def _sample_distinct_motif_shape(
			shape_len: int,
			existing: List[MotifShapeSpec],
			config: "GeneratorConfig",
			rng: np.random.Generator,
			*,
			shape_method_weights: Optional[Dict[str, float]] = None,
			bridge_prob: Optional[float] = None,
			method_mode: Optional[str] = None,
			segment_method_weights: Optional[Dict[str, float]] = None,
			symbol_scale: float = 1.0,
	) -> Tuple[np.ndarray, bool, dict]:
		"""Sample a normalized motif sub-shape distinct from existing symbols."""
		retry = max(1, int(config.schedule_motif_distinct_retry))
		best = None
		best_meta: dict = {}
		best_score = -np.inf
		for _ in range(retry):
			values, shape_meta = LatentCalendarLayer._sample_normalized_motif_shape(
				shape_len, config, rng,
				shape_method_weights=shape_method_weights,
				bridge_prob=bridge_prob,
				method_mode=method_mode,
				segment_method_weights=segment_method_weights,
				symbol_scale=symbol_scale,
			)
			if not existing:
				return values, True, shape_meta
			ok, score = LatentCalendarLayer._motif_shape_is_distinct(
				values, existing, config
			)
			if ok:
				return values, True, shape_meta
			if score > best_score:
				best = values
				best_meta = shape_meta
				best_score = score
		if best is not None:
			return best, False, best_meta
		values, shape_meta = LatentCalendarLayer._sample_normalized_motif_shape(
			shape_len, config, rng,
			shape_method_weights=shape_method_weights,
			bridge_prob=bridge_prob,
			symbol_scale=symbol_scale,
		)
		return values, False, shape_meta

	@staticmethod
	def _sample_normalized_motif_shape(
			shape_len: int,
			config: "GeneratorConfig",
			rng: np.random.Generator,
			*,
			shape_method_weights: Optional[Dict[str, float]] = None,
			bridge_prob: Optional[float] = None,
			method_mode: Optional[str] = None,
			segment_method_weights: Optional[Dict[str, float]] = None,
			symbol_scale: float = 1.0,
	) -> Tuple[np.ndarray, dict]:
		K_auto = _auto_K(shape_len)
		K = int(round(K_auto * rng.uniform(*config.schedule_motif_shape_K_jitter_range)))
		K = int(np.clip(K, 3, max(3, shape_len)))
		B = rng.uniform(*config.schedule_motif_shape_B_range)
		L_base = rng.uniform(*config.schedule_motif_shape_L_base_range)
		L = _auto_L(L_base, shape_len)
		method = config.schedule_motif_shape_method
		if str(method_mode or config.schedule_motif_shape_method_mode) == "mixed":
			method = "mixed"
		elif method == "random":
			method = _weighted_choice(shape_method_weights or config.schedule_motif_shape_method_weights, rng)
		bridge_p = config.schedule_motif_shape_bridge_prob if bridge_prob is None else bridge_prob
		bridge = bool(rng.random() < float(bridge_p))

		values = generate_atomic_shape(
			T=shape_len,
			K=K,
			B=B,
			L=L,
			bridge=bridge,
			method=str(method),
			rng=rng,
			segment_method_weights=(segment_method_weights or config.schedule_motif_shape_segment_method_weights),
			jump_prob=float(config.schedule_motif_shape_jump_prob),
			jump_scale_range=config.schedule_motif_shape_jump_scale_range,
			jump_bypass_L=bool(config.schedule_motif_shape_jump_bypass_L),
		).astype(float)
		values = values - float(np.mean(values))
		std = float(np.std(values))
		if std > 1e-8:
			values = values / std

		spike_meta: List[dict] = []
		if (float(config.schedule_motif_shape_spike_prob) > 0.0
				and rng.random() < float(config.schedule_motif_shape_spike_prob)):
			n_spikes = _inclusive_int(rng, config.schedule_motif_shape_spike_n_range)
			for _ in range(max(1, int(n_spikes))):
				magnitude = _sample_kernel_amplitude(
					rng,
					use_log=True,
					log_range=config.schedule_motif_shape_spike_amplitude_log_range,
					extreme_prob=config.schedule_motif_shape_spike_extreme_prob,
					extreme_range=config.schedule_motif_shape_spike_extreme_range,
				)
				cap = config.schedule_motif_shape_spike_post_scale_cap
				if cap is not None and abs(symbol_scale) > 1e-12:
					magnitude = min(float(magnitude), float(cap) / abs(float(symbol_scale)))
				sign = -1.0 if rng.random() < config.schedule_motif_shape_spike_negative_prob else 1.0
				amplitude = sign * float(magnitude)
				width_frac = float(rng.uniform(*config.schedule_motif_shape_spike_width_range))
				width_steps = int(np.clip(round(width_frac * shape_len), 2, max(2, shape_len)))
				kernel = str(_weighted_choice(config.schedule_motif_shape_spike_kernel_weights, rng))
				spike = _render_kernel(kernel, width_steps, amplitude)
				center = int(rng.integers(0, shape_len))
				start = center - width_steps // 2
				for j, val in enumerate(spike):
					idx = start + j
					if 0 <= idx < shape_len:
						values[idx] += float(val)
				spike_meta.append({
					"amplitude": float(amplitude),
					"magnitude": float(magnitude),
					"effective_amplitude_after_symbol_scale": float(amplitude * symbol_scale),
					"width_frac": width_frac,
					"width_steps": int(width_steps),
					"center": int(center),
					"kernel": kernel,
				})

		return values, {
			"method": str(method),
			"bridge": bool(bridge),
			"spike_meta": spike_meta or None,
		}

	@staticmethod
	def _motif_shape_is_distinct(
			values: np.ndarray,
			existing: List[MotifShapeSpec],
			config: "GeneratorConfig",
	) -> Tuple[bool, float]:
		min_distance = float(config.schedule_motif_min_shape_distance)
		max_corr = float(config.schedule_motif_max_shape_corr)
		worst_score = np.inf
		for spec in existing:
			other = np.asarray(spec.values, dtype=float)
			if other.size != values.size:
				grid_old = np.linspace(0.0, 1.0, other.size)
				grid_new = np.linspace(0.0, 1.0, values.size)
				other = np.interp(grid_new, grid_old, other)
			dist = float(np.sqrt(np.mean((values - other) ** 2)))
			denom = float(np.std(values) * np.std(other))
			corr = 0.0 if denom <= 1e-12 else float(np.corrcoef(values, other)[0, 1])
			score = min(dist / max(min_distance, 1e-12),
						max_corr / max(abs(corr), 1e-12))
			worst_score = min(worst_score, score)
			if dist < min_distance or abs(corr) > max_corr:
				return False, worst_score
		return True, worst_score

	@staticmethod
	def _sample_positive_ratio(
			lohi: Tuple[float, float],
			rng: np.random.Generator,
	) -> float:
		lo, hi = float(lohi[0]), float(lohi[1])
		if lo > 0 and hi > lo:
			return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		return float(rng.uniform(lo, hi))


# ============================================================
# 6. FM MODULE
# ============================================================

class FMModule:
	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator,
	) -> np.ndarray:
		if config.fm_L_range is not None:
			lo, hi = config.fm_L_range
			L = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		else:
			L = float(config.fm_L)
		raw = _causal_bounded_state(T, rng, L)
		rate = np.maximum(1e-3, 1.0 + float(config.fm_depth) * raw)
		phase = np.zeros(T, dtype=float)
		if T > 1:
			phase[1:] = np.cumsum(rate[:-1])
		# A causal warp may delay the source clock but never read signal[t+1:].
		source_phase = np.minimum(phase, np.arange(T, dtype=float))
		return np.interp(source_phase, np.arange(T, dtype=float), signal)


# ============================================================
# 7. AM MODULE
# ============================================================

class AMModule:
	def __call__(
			self, T: int, config: GeneratorConfig, rng: np.random.Generator
	) -> np.ndarray:
		if config.am_L_range is not None:
			lo, hi = config.am_L_range
			L = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		else:
			L = float(config.am_L)
		raw = _causal_bounded_state(T, rng, L)
		return config.am_min + (config.am_max - config.am_min) * (raw + 1.0) / 2.0


# ============================================================
# 7b. LAGGED DRIVER MODULE
# ============================================================

class LaggedDriverModule:
	"""Explicit latent driver plus delayed structured copies."""

	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
	) -> np.ndarray:
		if not (config.lagged_driver_enabled
				and float(config.lagged_driver_prob) > 0.0
				and rng.random() < float(config.lagged_driver_prob)):
			return signal

		driver, driver_meta = self._sample_driver(T, config, rng)
		direct_w = float(rng.uniform(*config.lagged_driver_direct_weight_range))
		n_lags = _inclusive_int(rng, config.lagged_driver_n_lags_range)
		lag_lo, lag_hi = config.lagged_driver_lag_range
		lag_lo = max(1, int(lag_lo))
		lag_hi = max(lag_lo, int(lag_hi))

		out = signal + direct_w * driver
		lags: List[int] = []
		delayed_weights: List[float] = []
		for _ in range(max(1, n_lags)):
			lag = int(_inclusive_int(rng, (lag_lo, min(lag_hi, max(1, T - 1)))))
			delayed = self._shift_driver(driver, lag, str(config.lagged_driver_padding_mode))
			w = float(rng.uniform(*config.lagged_driver_delayed_weight_range))
			out = out + w * delayed
			lags.append(lag)
			delayed_weights.append(w)

		if metadata is not None:
			metadata["lagged_driver"] = {
				"enabled": True,
				"driver": driver_meta,
				"direct_weight": direct_w,
				"lags": lags,
				"delayed_weights": delayed_weights,
			}
		return out

	@staticmethod
	def _shift_driver(driver: np.ndarray, lag: int, padding_mode: str) -> np.ndarray:
		lag = int(max(1, min(lag, len(driver) - 1)))
		if padding_mode == "zero":
			pad = np.zeros(lag, dtype=float)
		else:
			pad = np.repeat(float(driver[0]), lag)
		return np.concatenate([pad, driver[:-lag]])

	@staticmethod
	def _sample_driver(T: int, config: GeneratorConfig, rng: np.random.Generator) -> Tuple[np.ndarray, dict]:
		source = _weighted_choice(config.lagged_driver_source_weights, rng)
		C = max(8.0, float(getattr(config, "C", T)))
		P = float(np.exp(rng.uniform(np.log(16.0), np.log(max(24.0, min(C / 2.0, 192.0))))))
		t = np.arange(T, dtype=float)
		phase = (t / max(P, 1.0)) % 1.0
		if source == "canonical":
			if rng.random() < float(config.lagged_driver_square_prob):
				duty = float(rng.uniform(0.15, 0.45))
				driver = np.where(phase < duty, 1.0, -0.4)
				shape = "square"
			else:
				driver = np.sin(2.0 * np.pi * phase)
				shape = "sine"
		elif source == "motif":
			n_slots = int(_inclusive_int(rng, (3, 8)))
			levels = rng.uniform(-1.0, 1.0, size=n_slots)
			idx = np.floor(phase * n_slots).astype(int).clip(0, n_slots - 1)
			driver = levels[idx]
			shape = "slot_motif"
		else:
			driver = np.sin(2.0 * np.pi * phase)
			if rng.random() < float(config.lagged_driver_square_prob):
				P2 = float(np.exp(rng.uniform(np.log(24.0), np.log(max(32.0, min(C / 2.0, 224.0))))))
				phase2 = (t / max(P2, 1.0)) % 1.0
				driver = driver + 0.5 * np.where(phase2 < rng.uniform(0.15, 0.35), 1.0, -0.25)
				shape = "sine_plus_square"
			else:
				shape = "sine"
		# Normalize from the observable context only. The driver prefix therefore
		# does not change when a caller requests a different future length.
		ref = driver[:max(1, min(int(C), len(driver)))]
		ref_mean = float(np.mean(ref))
		ref_std = float(np.std(ref))
		if ref_std > 1e-8:
			driver = (driver - ref_mean) / ref_std
		return driver.astype(float), {"source": str(source), "period": float(P), "shape": shape}

# ============================================================
# 8. TREND MODULE (8-type library)
# ============================================================

class TrendModule:
	"""
    Trend library with 10 types:
      atomic_shape, random_walk, linear, piecewise_linear,
      step_function, markov_step_states, logistic, exponential,
      mean_reverting, damped_linear
    """

	def __call__(
			self, T: int, config: GeneratorConfig, rng: np.random.Generator,
			metadata: dict = None,
	) -> np.ndarray:
		if config.trend_type == "random":
			ttype = _weighted_choice(config.trend_type_weights, rng)
		else:
			ttype = config.trend_type

		dispatch = {
			"atomic_shape": self._atomic_shape,
			"random_walk": self._random_walk,
			"linear": self._linear,
			"piecewise_linear": self._piecewise_linear,
			"step_function": self._step_function,
			"markov_step_states": self._markov_step_states,
			"logistic": self._logistic,
			"exponential": self._exponential,
			"mean_reverting": self._mean_reverting,
			"damped_linear": self._damped_linear,
		}
		trend = dispatch[ttype](T, config, rng)
		if metadata is not None:
			metadata["trend_type"] = ttype
		return trend

	def _atomic_shape(self, T, cfg, rng):
		return float(cfg.trend_B) * _causal_bounded_state(T, rng, float(cfg.trend_L))

	def _random_walk(self, T, cfg, rng):
		drift_base = rng.uniform(*cfg.rw_drift_range)
		vol = rng.uniform(*cfg.rw_vol_range)
		geometric = rng.random() < cfg.rw_geometric_prob

		if cfg.rw_drift_atomic_modulation:
			drift_mod = _causal_bounded_state(T, rng, 0.0001)
			drift = drift_base * (1.0 + 0.5 * drift_mod)
		else:
			drift = np.full(T, drift_base)

		innovations = rng.normal(0, vol, size=T)

		if geometric:
			log_returns = drift + innovations
			log_level = np.cumsum(log_returns)
			log_level = log_level - log_level[0]
			clip_mag = max(0.0, float(getattr(cfg, "rw_log_clip_magnitude", 8.0)))
			if clip_mag > 0.0:
				log_level = np.clip(log_level, -clip_mag, clip_mag)
			# Start at a random positive level.
			start_level = rng.uniform(0.5, 5.0)
			trend = start_level * np.exp(log_level)
		else:
			trend = np.cumsum(drift + innovations)

		return trend

	def _linear(self, T, cfg, rng):
		slope = rng.uniform(*cfg.linear_slope_range)
		intercept = rng.uniform(*cfg.linear_intercept_range)
		return intercept + slope * np.arange(T, dtype=float)

	def _piecewise_linear(self, T, cfg, rng):
		n_seg = _inclusive_int(rng, cfg.pwl_n_segments_range)
		# Breakpoints.  Optional forecast-overlap placement deliberately puts
		# one slope break near C:C+H so the extrapolation problem is visible.
		n_bp = min(n_seg - 1, T - 2)
		bp_inner: List[int] = []
		if (n_bp > 0
				and float(getattr(cfg, "pwl_break_forecast_overlap_prob", 0.0)) > 0.0
				and rng.random() < float(getattr(cfg, "pwl_break_forecast_overlap_prob", 0.0))):
			lo_rel, hi_rel = getattr(cfg, "pwl_break_region", (-0.50, 1.00))
			H = max(1.0, float(getattr(cfg, "H", max(1, int(0.125 * T)))))
			C = float(getattr(cfg, "C", max(1, int(0.75 * T))))
			target = int(round(C + float(rng.uniform(float(lo_rel), float(hi_rel))) * H))
			target = int(np.clip(target, 1, T - 2))
			bp_inner.append(target)
		if n_bp > len(bp_inner):
			available = np.setdiff1d(np.arange(1, T - 1), np.asarray(bp_inner, dtype=int), assume_unique=False)
			if len(available) > 0:
				extra = rng.choice(available, size=min(n_bp - len(bp_inner), len(available)), replace=False)
				bp_inner.extend(int(x) for x in extra)
		bp = np.sort(np.asarray(bp_inner, dtype=int)) if bp_inner else np.array([], dtype=int)
		bp = np.concatenate([[0], bp, [T - 1]])
		n_seg = len(bp) - 1

		trend = np.empty(T)
		level = rng.uniform(-cfg.trend_B, cfg.trend_B)

		for seg in range(n_seg):
			t_start, t_end = bp[seg], bp[seg + 1]
			seg_len = t_end - t_start
			slope = rng.uniform(*cfg.pwl_slope_range)
			end_idx = t_end + (1 if seg == n_seg - 1 else 0)
			end_idx = min(end_idx, T)
			local_t = np.arange(t_start, end_idx) - t_start
			trend[t_start:end_idx] = level + slope * local_t
			if cfg.pwl_continuity:
				level = level + slope * seg_len
			else:
				level = level + slope * seg_len + rng.uniform(-1, 1)

		return trend


	def _step_function(self, T, cfg, rng):
		n_levels = _inclusive_int(rng, cfg.step_n_levels_range)
		levels = rng.uniform(-cfg.step_level_B, cfg.step_level_B, size=n_levels)

		# Generate dwell times
		remaining = T
		dwell_times = []
		for i in range(n_levels - 1):
			min_dwell = cfg.step_dwell_time_min
			max_dwell = max(min_dwell + 1, remaining - (n_levels - 1 - i) * min_dwell)
			dwell = rng.integers(min_dwell, max_dwell + 1)
			dwell_times.append(dwell)
			remaining -= dwell
		dwell_times.append(max(remaining, 1))

		trend = np.zeros(T)
		pos = 0
		for i, (level, dwell) in enumerate(zip(levels, dwell_times)):
			end = min(pos + dwell, T)
			trend[pos:end] = level
			# Smooth transition
			if i > 0 and pos < T:
				trans_steps = _inclusive_int(rng, cfg.step_transition_steps_range)
				trans_steps = min(trans_steps, dwell // 2, pos)
				if trans_steps > 1:
					prev_level = levels[i - 1]
					alpha = np.arange(1, trans_steps + 1) / (trans_steps + 1)
					end_r = min(pos + trans_steps, T)
					n_apply = end_r - pos
					trend[pos:end_r] = (1 - alpha[:n_apply]) * prev_level + alpha[:n_apply] * level
			pos = end

		return trend

	def _markov_step_states(self, T, cfg, rng):
		"""Flat Markov-like state levels with abrupt or near-abrupt transitions."""
		lo, hi = cfg.markov_step_n_states_range
		n_states = _inclusive_int(rng, (max(2, int(lo)), max(2, int(hi))))
		if str(cfg.markov_step_state_values_mode) == "fixed_grid":
			values = np.asarray(cfg.markov_step_fixed_values, dtype=float)
			if len(values) < n_states:
				extra = rng.uniform(*cfg.markov_step_state_value_range, size=n_states - len(values))
				values = np.concatenate([values, extra])
			values = rng.choice(values, size=n_states, replace=False if len(values) >= n_states else True)
		else:
			values = np.sort(rng.uniform(*cfg.markov_step_state_value_range, size=n_states))

		d_lo, d_hi = cfg.markov_step_dwell_range
		d_lo = max(1, int(d_lo))
		d_hi = max(d_lo, int(d_hi))
		tr_lo, tr_hi = cfg.markov_step_transition_steps_range
		tr_lo = max(0, int(tr_lo))
		tr_hi = max(tr_lo, int(tr_hi))

		out = np.empty(T, dtype=float)
		pos = 0
		state = int(rng.integers(0, n_states))
		prev_value = float(values[state])
		while pos < T:
			dwell = _inclusive_int(rng, (d_lo, d_hi))
			end = min(T, pos + dwell)
			value = float(values[state])
			out[pos:end] = value
			# Optional short transition ramp at the start of a new segment.
			if pos > 0 and tr_hi > 0:
				tr = _inclusive_int(rng, (tr_lo, tr_hi))
				tr = min(tr, end - pos, pos)
				if tr > 1:
					alpha = np.linspace(0.0, 1.0, tr + 2, endpoint=True)[1:-1]
					out[pos:pos + tr] = (1.0 - alpha) * prev_value + alpha * value
			prev_value = value
			pos = end
			if n_states > 1:
				if rng.random() < float(cfg.markov_step_revisit_prob):
					choices = [j for j in range(n_states) if j != state]
					state = int(rng.choice(choices))
				else:
					state = int(rng.integers(0, n_states))
		return out

	def _logistic(self, T, cfg, rng):
		K_base = rng.uniform(*cfg.logistic_K_range)
		rate = rng.uniform(*cfg.logistic_rate_range)
		mid_frac = rng.uniform(*cfg.logistic_midpoint_frac_range)
		midpoint = mid_frac * T
		floor = rng.uniform(*cfg.logistic_floor_range)

		variant = cfg.logistic_variant
		if variant == "random":
			variant = "gompertz" if rng.random() < 0.3 else "logistic"

		t = np.arange(T, dtype=float)

		if cfg.logistic_K_drift:
			K_mod = _causal_bounded_state(T, rng, 0.0002)
			K = K_base * (1.0 + 0.3 * K_mod)
		else:
			K = K_base

		if variant == "gompertz":
			trend = floor + K * np.exp(-np.exp(-rate * (t - midpoint)))
		else:
			exponent = np.clip(-rate * (t - midpoint), -50, 50)
			trend = floor + K / (1.0 + np.exp(exponent))

		return trend

	def _exponential(self, T, cfg, rng):
		rate_base = rng.uniform(*cfg.exp_rate_range)
		amplitude = rng.uniform(*cfg.exp_amplitude_range)

		t = np.arange(T, dtype=float)

		if cfg.exp_rate_modulation:
			rate_mod = _causal_bounded_state(T, rng, 0.0001)
			rate = rate_base * (1.0 + 0.3 * rate_mod)
		else:
			rate = rate_base

		exponent = np.cumsum(rate)
		exponent = np.clip(exponent, -np.log(cfg.exp_clip_magnitude), np.log(cfg.exp_clip_magnitude))
		trend = amplitude * np.exp(exponent)

		return trend

	def _mean_reverting(self, T, cfg, rng):
		theta = rng.uniform(*cfg.ou_theta_range)
		mu_base = rng.uniform(-cfg.ou_mu_B, cfg.ou_mu_B)
		sigma = rng.uniform(*cfg.ou_sigma_range)

		if cfg.ou_mu_drift:
			mu_mod = _causal_bounded_state(T, rng, 0.001)
			mu = mu_base + mu_mod
		else:
			mu = np.full(T, mu_base)

		noise = sigma * rng.normal(size=T)
		trend = _ou_process(mu, theta, sigma, noise)

		return trend

	def _damped_linear(self, T, cfg, rng):
		phi = rng.uniform(*cfg.damped_phi_range)
		slope = rng.uniform(*cfg.damped_slope_range)
		intercept = rng.uniform(-cfg.trend_B, cfg.trend_B)

		target = intercept + slope * np.arange(T, dtype=float)
		noise = cfg.damped_noise_std * rng.normal(size=T)
		noise[0] = 0.0  # first value is exactly target[0]
		trend = _damped_linear_process(target, phi, noise)

		return trend


# ============================================================
# 9. IMPULSE-RESPONSE MODULE (NEW)
# ============================================================

class ImpulseResponseModule:
	"""
    Discrete events with sharp onset and gradual decay: marketing lift,
    news shocks, earthquake aftershocks, demand spikes from promotions.
    """

	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
	) -> np.ndarray:
		"""Apply shocks from a forward hazard, independent of requested T."""
		rate = float(rng.uniform(*config.impulse_rate_per_1000_range))
		hazard = float(np.clip(rate / 1000.0, 0.0, 0.95))
		sig_std = float(np.std(_calibration_view(signal, config))) + 1e-12
		out = signal.copy()
		event_times: List[int] = []

		if config.impulse_sign == "positive":
			sign_fn = lambda: 1.0
		elif config.impulse_sign == "negative":
			sign_fn = lambda: -1.0
		else:
			sign_fn = lambda: -1.0 if rng.random() < 0.5 else 1.0

		for t_event in range(1, T):
			if len(event_times) >= int(config.impulse_max):
				break
			if rng.random() >= hazard:
				continue

			amplitude = (
				float(rng.uniform(*config.impulse_amplitude_range))
				* sig_std * sign_fn()
			)
			rise_steps = _inclusive_int(rng, config.impulse_rise_steps_range)
			half_life = max(
				1, _inclusive_int(rng, config.impulse_decay_halflife_range)
			)
			dtype = config.impulse_decay_type
			if dtype == "random":
				dtype = rng.choice(["exponential", "power_law", "atomic_shape"])

			decay_len = min(int(half_life * 5), T - t_event)
			if decay_len < 1:
				continue
			kernel_len = rise_steps + decay_len
			kernel = np.zeros(kernel_len)
			if rise_steps > 0:
				n_rise = min(rise_steps, kernel_len)
				kernel[:n_rise] = (
					amplitude * np.arange(1, n_rise + 1) / (rise_steps + 1)
				)

			t_decay = np.arange(decay_len, dtype=float)
			if dtype == "exponential":
				tau = half_life / np.log(2)
				decay = amplitude * np.exp(-t_decay / max(tau, 1))
			elif dtype == "power_law":
				alpha = np.log(2) / np.log(max(half_life, 2))
				decay = amplitude / (1.0 + t_decay) ** alpha
			else:
				decay = generate_atomic_shape(
					T=decay_len, K=min(5, decay_len), B=abs(amplitude),
					L=abs(amplitude) / max(decay_len * 0.1, 1),
					bridge=False, start_val=amplitude, end_val=0.0,
					method="pchip", rng=rng,
				)

			kernel[rise_steps:rise_steps + decay_len] = decay
			k_len = min(kernel_len, T - t_event)
			out[t_event:t_event + k_len] += kernel[:k_len]
			event_times.append(int(t_event))

			if (
					len(event_times) < int(config.impulse_max)
					and rng.random() < config.impulse_cluster_prob):
				child_delay = int(rng.integers(1, 20))
				child_t = t_event + child_delay
				if child_t < T:
					child_amp = amplitude * float(rng.uniform(0.3, 0.7))
					child_hl = max(2, half_life // 2)
					child_len = min(int(child_hl * 4), T - child_t)
					if child_len > 0:
						tau_c = child_hl / np.log(2)
						child_decay = child_amp * np.exp(
							-np.arange(child_len, dtype=float) / max(tau_c, 1)
						)
						out[child_t:child_t + child_len] += child_decay
						event_times.append(int(child_t))

		if metadata is not None:
			metadata["n_impulse_events"] = len(event_times)
			metadata["impulse_locations"] = sorted(event_times)
			metadata["impulse_hazard_per_step"] = hazard
		return out

# ============================================================
# 10. CHANGEPOINT / REGIME SHIFT MODULE
# ============================================================

class ChangepointModule:
	"""
    Structural breaks with type taxonomy: level, slope, variance, seasonal, combined.
    Lambda scales with T. Gaussian kernel for local mean estimation.
    """

	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
	) -> Tuple[np.ndarray, np.ndarray]:
		"""Sample regime changes from a forward hazard, never from total T."""
		hazard = float(np.clip(
			float(config.changepoint_rate_per_1000) / 1000.0, 0.0, 0.95
		))
		if config.changepoint_max is None:
			cap = int(config.changepoint_absolute_safety)
		else:
			cap = max(0, int(config.changepoint_max))

		out = signal.copy()
		noise_var_mult = np.ones(T)
		cp_locs: List[int] = []
		cp_types: List[str] = []

		for cp_loc in range(1, T):
			if len(cp_locs) >= cap:
				break
			if rng.random() >= hazard:
				continue
			cp_type = str(_weighted_choice(config.changepoint_type_weights, rng))
			cp_locs.append(int(cp_loc))
			cp_types.append(cp_type)
			trans_steps = _inclusive_int(
				rng, config.changepoint_transition_steps_range
			)
			transition = self._sigmoid_transition(T, cp_loc, trans_steps)

			if cp_type in ("level", "combined"):
				shift = rng.uniform(
					-config.changepoint_level_shift_B,
					config.changepoint_level_shift_B,
				)
				out += shift * transition

			if cp_type in ("slope", "combined"):
				slope_change = rng.uniform(
					-config.changepoint_slope_change_B,
					config.changepoint_slope_change_B,
				)
				t_idx = np.arange(T, dtype=float) - cp_loc
				out += np.maximum(t_idx, 0.0) * slope_change * transition

			if cp_type in ("variance", "combined"):
				var_factor = rng.uniform(*config.changepoint_noise_var_range)
				noise_var_mult *= 1.0 + (var_factor - 1.0) * transition

			if cp_type in ("seasonal", "combined"):
				amp_factor = rng.uniform(*config.changepoint_seasonal_amp_range)
				local_mean = self._causal_smooth(out, window=50)
				osc = out - local_mean
				out = local_mean + osc * (
					1.0 + (amp_factor - 1.0) * transition
				)

		if metadata is not None:
			metadata["n_changepoints"] = len(cp_locs)
			metadata["changepoint_locations"] = cp_locs
			metadata["changepoint_types"] = cp_types
			metadata["changepoint_hazard_per_step"] = hazard
		return out, noise_var_mult
	@staticmethod
	def _sigmoid_transition(T: int, cp_loc: int, width: int) -> np.ndarray:
		t = np.arange(T, dtype=float)
		if width <= 1:
			return (t >= cp_loc).astype(float)
		rel = np.maximum(t - float(cp_loc), 0.0)
		transition = 1.0 - np.exp(-6.0 * rel / max(float(width), 1.0))
		transition[t < cp_loc] = 0.0
		return transition

	@staticmethod
	def _causal_smooth(signal: np.ndarray, window: int) -> np.ndarray:
		if window < 2 or len(signal) < 2:
			return signal.copy()
		alpha = 2.0 / (float(window) + 1.0)
		out = np.empty_like(signal, dtype=float)
		out[0] = float(signal[0])
		for t in range(1, len(signal)):
			out[t] = alpha * float(signal[t]) + (1.0 - alpha) * out[t - 1]
		return out


# ============================================================
# 11. AR / GARCH RESIDUALS MODULE
# ============================================================

class ARResidualModule:
	"""
    ARMA(p,q) residuals with optional SAR terms and GARCH/GJR-GARCH
    volatility dynamics. Uses scipy.signal.lfilter for the ARMA filter.
    """

	def __call__(
			self, T: int, signal_std: float, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
			dominant_period: int = None,
	) -> np.ndarray:
		p = rng.integers(config.ar_order_range[0], config.ar_order_range[1] + 1)
		q = rng.integers(config.ar_ma_order_range[0], config.ar_ma_order_range[1] + 1)

		ar_coeffs = self._sample_stationary_ar(p, rng)
		ma_coeffs = rng.uniform(-0.8, 0.8, size=q) if q > 0 else np.array([])

		base_std = max(signal_std, float(config.ar_innovation_std_floor)) * config.ar_variance_scale

		# Choose volatility model
		if config.ar_vol_model == "random":
			vol_model = _weighted_choice(config.ar_vol_model_weights, rng)
		else:
			vol_model = config.ar_vol_model

		# Generate innovations with volatility dynamics
		if vol_model == "garch" or vol_model == "gjr_garch":
			innovations = self._garch_innovations(T, base_std, config, rng, gjr=(vol_model == "gjr_garch"))
		elif vol_model == "atomic_shape":
			hetero_env = _causal_bounded_state(T, rng, 0.005)
			hetero_env = 0.3 + 1.7 * (hetero_env + 1.0) / 2.0
			innovations = rng.normal(0, 1, size=T) * base_std * hetero_env
		else:  # constant
			innovations = rng.normal(0, 1, size=T) * base_std

		# ARMA filter via lfilter
		# Transfer function: H(z) = (1 + θ₁z⁻¹ + ... + θ_q z⁻ᵠ) / (1 - φ₁z⁻¹ - ... - φ_p z⁻ᵖ)
		ma_poly = np.concatenate([[1.0], ma_coeffs]) if q > 0 else np.array([1.0])
		ar_poly = np.concatenate([[1.0], -ar_coeffs])
		residuals = lfilter(ma_poly, ar_poly, innovations)

		# Optional seasonal AR term
		if (config.ar_seasonal_enabled and dominant_period is not None
				and dominant_period > 1 and rng.random() < config.ar_seasonal_prob):
			P = int(dominant_period)
			sar_coeff = rng.uniform(*config.ar_seasonal_coeff_range)
			residuals = _sar_vectorised(residuals, P, sar_coeff)

		if metadata is not None:
			metadata["ar_order"] = int(p)
			metadata["ma_order"] = int(q)
			metadata["ar_vol_model"] = vol_model

		return residuals

	def _garch_innovations(
			self, T: int, base_std: float, config: GeneratorConfig,
			rng: np.random.Generator, gjr: bool = False,
	) -> np.ndarray:
		omega = rng.uniform(*config.garch_omega_range) * base_std ** 2
		alpha = rng.uniform(*config.garch_alpha_range)
		beta_max = min(config.garch_beta_range[1], 0.999 - alpha)
		beta_min = min(config.garch_beta_range[0], beta_max)
		beta = rng.uniform(beta_min, beta_max)

		gamma = 0.0
		if gjr:
			gamma_max = min(config.gjr_gamma_range[1], 2.0 * (0.999 - alpha - beta))
			gamma_min = min(config.gjr_gamma_range[0], gamma_max)
			gamma = rng.uniform(gamma_min, max(gamma_min, gamma_max))

		z = rng.normal(0, 1, size=T)
		unconditional_var = omega / max(1.0 - alpha - beta - 0.5 * gamma, 0.01)
		eps = _garch_loop(z, omega, alpha, beta, gamma, unconditional_var, gjr)
		return eps

	@staticmethod
	def _sample_stationary_ar(p: int, rng: np.random.Generator) -> np.ndarray:
		if p == 0:
			return np.array([])
		pacf = rng.uniform(-0.95, 0.95, size=p)
		ar = np.zeros(p)
		ar[0] = pacf[0]
		for k in range(1, p):
			ar_prev = ar[:k].copy()
			ar[k] = pacf[k]
			for j in range(k):
				ar[j] = ar_prev[j] - pacf[k] * ar_prev[k - 1 - j]
		return ar


# ============================================================
# 12. LONG-RANGE DEPENDENCE MODULE
# ============================================================

class LongRangeDependenceModule:
	"""
    Fractional Gaussian Noise (fGn) or ARFIMA.
    Full Hurst range (0.05, 0.98) including anti-persistent.
    Can target level, volatility, or both.
    """

	def __call__(
			self, T: int, signal_std: float, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
	) -> Tuple[np.ndarray, Optional[np.ndarray]]:
		"""
        Returns
        -------
        level_component : np.ndarray of shape (T,) — additive to signal
        vol_component   : np.ndarray of shape (T,) or None — multiplicative to noise variance
        """
		H = rng.uniform(*config.lrd_hurst_range)

		# Choose mode
		if config.lrd_mode == "random":
			mode = "additive_fgn" if rng.random() < 0.6 else "arfima"
		else:
			mode = config.lrd_mode

		# Choose target
		if config.lrd_target == "random":
			target = _weighted_choice(config.lrd_target_weights, rng)
		else:
			target = config.lrd_target

		if mode == "arfima":
			d = rng.uniform(*config.arfima_d_range)
			memory_process = self._generate_arfima(
				T, d, rng, truncation=config.arfima_truncation
			)
		else:
			# A finite causal fractional filter approximates fGn while preserving
			# prefix invariance. FFT/circulant embedding changes the whole prefix
			# when T changes and is therefore unsuitable for context->horizon data.
			d = float(np.clip(H - 0.5, -0.45, 0.48))
			memory_process = self._generate_fgn(
				T, H, rng, truncation=config.arfima_truncation
			)

		# Only context statistics calibrate a process that affects the context.
		z = _calibration_standardize(memory_process, config)
		amp = max(0.0, float(config.lrd_amplitude_scale))
		level_scale = max(
			float(signal_std), float(config.lrd_signal_std_floor)
		) * amp

		level_component = np.zeros(T)
		vol_component = None

		if target == "level":
			level_component = z * level_scale
		elif target == "volatility":
			vol_component = np.exp(0.5 * amp * z)
		elif target == "both":
			level_component = z * level_scale * 0.7
			vol_component = np.exp(0.5 * (0.3 * amp) * z)

		if metadata is not None:
			metadata["hurst_exponent"] = float(H)
			metadata["lrd_target"] = target
			metadata["lrd_mode"] = mode
			metadata["lrd_amplitude_scale"] = amp
			if mode == "arfima":
				metadata["arfima_d"] = float(d)

		return level_component, vol_component

	@staticmethod
	def _generate_fgn(
			T: int, H: float, rng: np.random.Generator, truncation: int = 100,
	) -> np.ndarray:
		"""Causal finite-memory approximation to fractional Gaussian noise."""
		d = float(np.clip(float(H) - 0.5, -0.45, 0.48))
		n_coeff = min(max(2, int(truncation)), T)
		coeffs = _arfima_coeffs(d, n_coeff)
		eps = rng.normal(0.0, 1.0, size=T)
		return np.convolve(eps, coeffs, mode="full")[:T]

	@staticmethod
	def _generate_arfima(T: int, d: float, rng: np.random.Generator,
						 truncation: int = 100) -> np.ndarray:
		"""Generate ARFIMA(0,d,0) via truncated fractional integration."""
		n_coeff = min(truncation, T)
		pi_coeffs = _arfima_coeffs(d, n_coeff)

		# Generate white noise and apply fractional filter
		eps = rng.normal(0, 1, size=T)
		# Convolve (causal filter)
		result = np.convolve(eps, pi_coeffs[:T], mode="full")[:T]
		return result


# ============================================================
# 13. INTERMITTENCY MODULE
# ============================================================

class IntermittencyModule:
	"""
    Transforms latent signal into different data regimes.
    Modes: sparse, counts, HMM (semi-Markov, per-state dynamics),
    ZIP, ZINB, Hawkes, Croston, self-correcting.
    """

	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
	) -> np.ndarray:
		if config.intermittency_mode == "random":
			mode = IntermittencyMode(_weighted_choice(
				config.intermittency_mode_weights, rng
			))
		else:
			mode = IntermittencyMode(config.intermittency_mode)

		if metadata is not None:
			metadata["intermittency_mode"] = mode.value

		if mode == IntermittencyMode.NONE:
			return signal

		if mode == IntermittencyMode.SPARSE_CONTINUOUS:
			return self._sparse_continuous(signal, T, config, rng, metadata=metadata)

		dispatch = {
			IntermittencyMode.DISCRETE_COUNTS: self._discrete_counts,
			IntermittencyMode.HMM_MULTISTATE: self._hmm_multistate,
			IntermittencyMode.ZIP: self._zip,
			IntermittencyMode.ZINB: self._zinb,
			IntermittencyMode.HAWKES_CONTINUOUS: self._hawkes_continuous,
			IntermittencyMode.CROSTON: self._croston,
			IntermittencyMode.SELF_CORRECTING: self._self_correcting,
		}
		return dispatch[mode](signal, T, config, rng, metadata=metadata)

	def _periodic_intensity_gate(
			self,
			T: int,
			cfg: GeneratorConfig,
			rng: np.random.Generator,
			metadata: dict = None,
			*,
			kind: str = "count_intensity",
	) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[dict]]:
		"""Optionally sample an intermittency gate for count/intensity branches.

		Returns ``(soft_gate, exact_off_mask, meta)``. The soft gate can multiply
		an intensity/rate. When the exact-zero branch fires, the off mask should
		also zero out simulated values so off-phases are truly zero rather than a
		low nonzero rate.
		"""
		if not bool(getattr(cfg, "intermittency_periodic_gate_applies_to_counts", True)):
			return None, None, None
		prob = float(getattr(cfg, "intermittency_periodic_gate_prob", 0.0))
		if prob <= 0.0 or rng.random() >= prob:
			return None, None, None
		gate, meta = _sample_periodic_gate(
			T, rng,
			getattr(cfg, "intermittency_periodic_duty_mode_weights"),
			getattr(cfg, "intermittency_periodic_duty_ranges"),
			getattr(cfg, "intermittency_periodic_edge_softness_range"),
			period_range=getattr(cfg, "intermittency_periodic_period_range", (8, 512)),
			context_length=getattr(cfg, "C", T),
			period_mode=getattr(cfg, "intermittency_periodic_period_mode", "context_visible_cycles"),
			visible_cycle_mode_weights=getattr(cfg, "intermittency_periodic_visible_cycle_mode_weights", None),
			visible_cycle_ranges=getattr(cfg, "intermittency_periodic_visible_cycle_ranges", None),
			visible_cycle_sampling=getattr(cfg, "intermittency_periodic_visible_cycle_sampling", "log_uniform"),
			min_period=getattr(cfg, "intermittency_periodic_min_period", 8),
			max_period_frac_of_context=getattr(cfg, "intermittency_periodic_max_period_frac_of_context", 0.95),
		)
		exact_zero = bool(rng.random() < float(getattr(cfg, "intermittency_periodic_exact_zero_prob", 0.0)))
		off_mask = (gate <= 0.5) if exact_zero else None
		meta.update({
			"kind": "intermittency_count_intensity",
			"target": str(kind),
			"exact_zero_off_state": exact_zero,
		})
		if metadata is not None:
			metadata.setdefault("intermittency_periodic_intensity_gates", []).append(meta)
		return gate, off_mask, meta

	def _sparse_continuous(self, signal, T, cfg, rng, metadata: dict = None):
		on_frac = rng.uniform(*cfg.sparse_on_fraction_range)

		if cfg.sparse_gate_mode == "random":
			if (float(getattr(cfg, "intermittency_periodic_gate_prob", 0.0)) > 0.0
					and rng.random() < float(getattr(cfg, "intermittency_periodic_gate_prob", 0.0))):
				gate_mode = "periodic"
			else:
				gate_mode = "semi_markov" if rng.random() < 0.4 else "atomic_shape"
		else:
			gate_mode = cfg.sparse_gate_mode

		gate_meta = {"mode": str(gate_mode), "on_fraction_sampled": float(on_frac)}
		if gate_mode == "semi_markov":
			gate = self._semi_markov_gate(T, on_frac, cfg, rng)
		elif gate_mode == "periodic":
			gate, pg_meta = _sample_periodic_gate(
				T, rng,
				getattr(cfg, "intermittency_periodic_duty_mode_weights"),
				getattr(cfg, "intermittency_periodic_duty_ranges"),
				getattr(cfg, "intermittency_periodic_edge_softness_range"),
				period_range=getattr(cfg, "intermittency_periodic_period_range", (8, 512)),
				requested_duty=on_frac,
				context_length=getattr(cfg, "C", T),
				period_mode=getattr(cfg, "intermittency_periodic_period_mode", "context_visible_cycles"),
				visible_cycle_mode_weights=getattr(cfg, "intermittency_periodic_visible_cycle_mode_weights", None),
				visible_cycle_ranges=getattr(cfg, "intermittency_periodic_visible_cycle_ranges", None),
				visible_cycle_sampling=getattr(cfg, "intermittency_periodic_visible_cycle_sampling", "log_uniform"),
				min_period=getattr(cfg, "intermittency_periodic_min_period", 8),
				max_period_frac_of_context=getattr(cfg, "intermittency_periodic_max_period_frac_of_context", 0.95),
			)
			pg_meta["kind"] = "intermittency"
			gate_meta.update(pg_meta)
		else:
			gate_raw = _causal_bounded_state(T, rng, 0.02)
			gate_01 = (gate_raw + 1.0) / 2.0
			threshold = np.quantile(_calibration_view(gate_01, cfg), 1.0 - on_frac)
			steepness = rng.uniform(10, 30)
			gate = _stable_sigmoid(steepness * (gate_01 - threshold))
			gate_meta.update({
				"threshold": float(threshold),
				"edge_softness": float(steepness),
				"gate_mean": float(np.mean(gate)),
			})

		if metadata is not None:
			metadata["intermittency_gate"] = gate_meta
		noise_floor = rng.normal(0, cfg.sparse_zero_noise_std, size=T)
		return gate * signal + (1.0 - gate) * noise_floor

	def _semi_markov_gate(self, T, on_frac, cfg, rng):
		"""Generate on/off gate with Gamma-distributed durations."""
		gate = np.zeros(T)
		# Mean durations from on_frac
		C_ref = max(1, int(getattr(cfg, "C", T)))
		mean_on = max(5, C_ref * on_frac / 10)
		mean_off = max(5, C_ref * (1 - on_frac) / 10)

		t = 0
		state = rng.random() < on_frac  # start on or off
		while t < T:
			if state:
				dur = max(1, int(rng.gamma(cfg.sparse_on_duration_shape,
										   mean_on / cfg.sparse_on_duration_shape)))
				gate[t:min(t + dur, T)] = 1.0
			else:
				dur = max(1, int(rng.gamma(cfg.sparse_off_duration_shape,
										   mean_off / cfg.sparse_off_duration_shape)))
			t += dur
			state = not state

		# Smooth edges
		kernel_size = max(3, C_ref // 200)
		if kernel_size > 1:
			kernel = np.ones(kernel_size) / kernel_size
			gate = np.convolve(gate, kernel, mode="full")[:T]
			gate = np.clip(gate, 0, 1)
		return gate

	def _discrete_counts(self, signal, T, cfg, rng, metadata: dict = None):
		sig_norm = _calibration_standardize(signal, cfg)
		sig_norm = np.clip(sig_norm, -3, 3)
		rate_scale = rng.uniform(*cfg.count_rate_scale_range)
		rate = rate_scale * np.exp(sig_norm)
		gate, off_mask, _gate_meta = self._periodic_intensity_gate(
			T, cfg, rng, metadata=metadata, kind="discrete_counts_rate",
		)
		if gate is not None:
			rate = rate * gate
		if off_mask is not None:
			rate = rate.copy()
			rate[off_mask] = 0.0

		family = cfg.count_family
		if family == "random":
			family = "negbin" if rng.random() < 0.4 else "poisson"

		if family == "negbin":
			r = rng.uniform(*cfg.count_negbin_r_range)
			p = r / (r + rate)
			p = np.clip(p, 1e-6, 1 - 1e-6)
			counts = rng.negative_binomial(r, p).astype(float)
		else:
			counts = rng.poisson(np.clip(rate, 0, 1e6)).astype(float)
		if off_mask is not None:
			counts[off_mask] = 0.0
		return counts

	def _hmm_multistate(self, signal, T, cfg, rng, metadata: dict = None):
		K = _inclusive_int(rng, cfg.hmm_n_states_range)
		use_semi_markov = (cfg.hmm_semi_markov_enabled
						   and rng.random() < cfg.hmm_semi_markov_prob)

		# Per-state parameters
		state_amp_mult = rng.uniform(0.3, 2.0, size=K)
		state_noise_mult = rng.uniform(0.3, 3.0, size=K)
		state_ar1_coeff = rng.uniform(-0.3, 0.9, size=K) if cfg.hmm_per_state_dynamics else np.zeros(K)
		state_level_offset = rng.uniform(-2, 2, size=K)

		# Transition matrix
		self_prob = rng.uniform(*cfg.hmm_state_persistence_range)
		trans_mat = np.full((K, K), (1 - self_prob) / max(K - 1, 1))
		np.fill_diagonal(trans_mat, self_prob)

		# State sequence
		if use_semi_markov:
			state_seq = self._semi_markov_states(T, K, trans_mat, cfg, rng)
		else:
			state_seq = np.zeros(T, dtype=int)
			state_seq[0] = rng.integers(0, K)
			for t in range(1, T):
				state_seq[t] = rng.choice(K, p=trans_mat[state_seq[t - 1]])

		# Build output — vectorised over time
		base = signal * state_amp_mult[state_seq] + state_level_offset[state_seq]
		out = base.copy()
		if cfg.hmm_per_state_dynamics:
			# AR(1) per-state dynamics require a sequential pass
			for t in range(1, T):
				s = state_seq[t]
				ar_contrib = state_ar1_coeff[s] * (out[t - 1] - state_level_offset[s])
				out[t] = base[t] + ar_contrib * 0.3 + rng.normal(0, 0.1 * state_noise_mult[s])
		else:
			noise = rng.normal(0, 1, size=T) * 0.1 * state_noise_mult[state_seq]
			out += noise

		# Smooth transitions — vectorised detection, short ramp per changepoint
		blend_w = max(3, T // 100)
		change_points = np.where(state_seq[1:] != state_seq[:-1])[0] + 1
		for t in change_points:
			ramp_len = min(blend_w, T - t)
			old_s = state_seq[t - 1]
			new_s = state_seq[t]
			alpha = np.arange(1, ramp_len + 1) / (ramp_len + 1)
			end = t + ramp_len
			old_val = signal[t:end] * state_amp_mult[old_s] + state_level_offset[old_s]
			new_val = signal[t:end] * state_amp_mult[new_s] + state_level_offset[new_s]
			out[t:end] = (1 - alpha) * old_val + alpha * new_val
		return out

	def _semi_markov_states(self, T, K, trans_mat, cfg, rng):
		"""Generate state sequence with Gamma-distributed durations."""
		state_seq = np.zeros(T, dtype=int)
		t = 0
		current_state = rng.integers(0, K)
		while t < T:
			# Duration from Gamma (shape=2 gives peaked distribution)
			mean_dur = 1.0 / (1.0 - trans_mat[current_state, current_state] + 1e-6)
			dur = max(1, int(rng.gamma(2.0, mean_dur / 2.0)))
			state_seq[t:min(t + dur, T)] = current_state
			t += dur
			# Transition to next state
			off_diag = trans_mat[current_state].copy()
			off_diag[current_state] = 0
			s = off_diag.sum()
			if s > 0:
				off_diag /= s
				current_state = rng.choice(K, p=off_diag)
			else:
				current_state = rng.integers(0, K)
		return state_seq

	def _zip(self, signal, T, cfg, rng, metadata: dict = None):
		sig_norm = _calibration_standardize(signal, cfg)
		sig_norm = np.clip(sig_norm, -3, 3)
		rate_scale = rng.uniform(*cfg.count_rate_scale_range)
		rate = rate_scale * np.exp(sig_norm)
		gate, off_mask, _gate_meta = self._periodic_intensity_gate(
			T, cfg, rng, metadata=metadata, kind="zip_rate",
		)
		if gate is not None:
			rate = rate * gate
		if off_mask is not None:
			rate = rate.copy()
			rate[off_mask] = 0.0
		counts = rng.poisson(np.clip(rate, 0, 1e6)).astype(float)

		inflate_raw = _causal_bounded_state(T, rng, cfg.zi_inflate_L)
		zi_lo, zi_hi = cfg.zi_zero_inflate_range
		pi_t = zi_lo + (zi_hi - zi_lo) * (inflate_raw + 1.0) / 2.0
		zero_mask = rng.random(T) < pi_t
		counts[zero_mask] = 0.0
		if off_mask is not None:
			counts[off_mask] = 0.0
		return counts

	def _zinb(self, signal, T, cfg, rng, metadata: dict = None):
		sig_norm = _calibration_standardize(signal, cfg)
		sig_norm = np.clip(sig_norm, -3, 3)
		rate_scale = rng.uniform(*cfg.count_rate_scale_range)
		rate = rate_scale * np.exp(sig_norm)
		gate, off_mask, _gate_meta = self._periodic_intensity_gate(
			T, cfg, rng, metadata=metadata, kind="zinb_rate",
		)
		if gate is not None:
			rate = rate * gate
		if off_mask is not None:
			rate = rate.copy()
			rate[off_mask] = 0.0

		r = rng.uniform(*cfg.zinb_r_range)
		p = r / (r + rate)
		p = np.clip(p, 1e-6, 1 - 1e-6)
		counts = rng.negative_binomial(r, p).astype(float)

		inflate_raw = _causal_bounded_state(T, rng, cfg.zi_inflate_L)
		zi_lo, zi_hi = cfg.zi_zero_inflate_range
		pi_t = zi_lo + (zi_hi - zi_lo) * (inflate_raw + 1.0) / 2.0
		zero_mask = rng.random(T) < pi_t
		counts[zero_mask] = 0.0
		if off_mask is not None:
			counts[off_mask] = 0.0
		return counts

	def _hawkes_continuous(self, signal, T, cfg, rng, metadata: dict = None):
		"""Causal discrete-time Hawkes process with exponentially decaying state."""
		sig_norm = np.clip(_calibration_standardize(signal, cfg), -2, 2)
		mu_base = float(rng.uniform(*cfg.hawkes_baseline_range))
		mu_t = mu_base * np.exp(0.5 * sig_norm)
		gate, off_mask, _gate_meta = self._periodic_intensity_gate(
			T, cfg, rng, metadata=metadata, kind="hawkes_baseline",
		)
		if gate is not None:
			mu_t = mu_t * gate
		if off_mask is not None:
			mu_t = mu_t.copy()
			mu_t[off_mask] = 0.0

		alpha = float(rng.uniform(*cfg.hawkes_alpha_range))
		beta = float(rng.uniform(*cfg.hawkes_beta_range))
		if alpha >= beta:
			alpha = beta * 0.8
		decay = float(np.exp(-max(beta, 1e-6)))
		excitation = 0.0
		mark_state = 0.0
		n_events = 0
		out = np.zeros(T)

		for t in range(T):
			excitation *= decay
			mark_state *= decay
			is_off = bool(off_mask is not None and off_mask[t])
			intensity = 0.0 if is_off else max(0.0, float(mu_t[t]) + excitation)
			events_t = int(rng.poisson(min(intensity, 5.0)))
			if events_t > 0:
				n_events += events_t
				excitation += alpha * events_t
				mark_scale = max(
					0.05, 1.0 + 0.25 * float(sig_norm[t])
				)
				mark_state += float(rng.gamma(
					shape=max(events_t, 1), scale=mark_scale
				))
			out[t] = 0.0 if is_off else mark_state

		if metadata is not None:
			metadata["hawkes_event_count"] = int(n_events)
			metadata["hawkes_alpha"] = alpha
			metadata["hawkes_beta"] = beta
		return out
	def _croston(self, signal, T, cfg, rng, metadata: dict = None):
		"""Croston/SBA intermittent demand: geometric inter-arrivals × gamma sizes."""
		interval_mean = rng.uniform(*cfg.croston_interval_mean_range)
		size_shape = rng.uniform(*cfg.croston_size_shape_range)
		size_scale = rng.uniform(*cfg.croston_size_scale_range)

		# Time-varying interval probability (modulated by signal)
		if cfg.croston_interval_modulation:
			sig_norm = _calibration_standardize(signal, cfg)
			sig_norm = np.clip(sig_norm, -2, 2)
			p_demand = (1.0 / interval_mean) * np.exp(0.3 * sig_norm)
			p_demand = np.clip(p_demand, 0.001, 0.95)
		else:
			p_demand = np.full(T, 1.0 / interval_mean)

		gate, off_mask, _gate_meta = self._periodic_intensity_gate(
			T, cfg, rng, metadata=metadata, kind="croston_demand_probability",
		)
		if gate is not None:
			p_demand = p_demand * gate
		if off_mask is not None:
			p_demand = p_demand.copy()
			p_demand[off_mask] = 0.0

		out = np.zeros(T)
		demand_mask = rng.random(T) < p_demand
		n_demand = demand_mask.sum()
		if n_demand > 0:
			out[demand_mask] = rng.gamma(size_shape, size_scale, size=n_demand)
		if off_mask is not None:
			out[off_mask] = 0.0
		return out

	def _self_correcting(self, signal, T, cfg, rng, metadata: dict = None):
		"""Self-correcting process: intensity decreases after events."""
		mu = rng.uniform(*cfg.sc_mu_range)
		sc_alpha = rng.uniform(*cfg.sc_alpha_range)

		# Baseline modulated by signal
		sig_norm = _calibration_standardize(signal, cfg)
		sig_norm = np.clip(sig_norm, -2, 2)
		gate, off_mask, _gate_meta = self._periodic_intensity_gate(
			T, cfg, rng, metadata=metadata, kind="self_correcting_intensity",
		)

		out = np.zeros(T)
		n_events = 0
		event_times = []

		for t in range(T):
			lambda_t = np.exp(mu * t + 0.3 * sig_norm[t] - sc_alpha * n_events)
			if gate is not None:
				lambda_t *= float(gate[t])
			lambda_t = min(lambda_t, 1.0)
			if off_mask is not None and off_mask[t]:
				lambda_t = 0.0
			if rng.random() < lambda_t:
				n_events += 1
				event_times.append(t)
				out[t] = rng.exponential(1.0) + 0.5

		if off_mask is not None:
			out[off_mask] = 0.0
		return out

	def _gp_tail_splice(self, s, config, rng):
		pct = rng.uniform(*config.gp_threshold_percentile_range)
		xi = rng.uniform(*config.gp_xi_range)

		threshold_hi = np.percentile(s, pct)
		out = s.copy()
		# Upper tail
		mask_hi = s > threshold_hi
		n_hi = mask_hi.sum()
		if n_hi > 0:
			if xi > 1e-6:
				u = rng.uniform(0, 1, size=n_hi)
				gp_samples = threshold_hi + (1.0 / xi) * ((1 - u) ** (-xi) - 1)
			else:
				gp_samples = threshold_hi + rng.exponential(1.0, size=n_hi)
			out[mask_hi] = gp_samples

		# Lower tail
		if rng.random() < config.gp_apply_both_tails_prob:
			threshold_lo = np.percentile(s, 100 - pct)
			mask_lo = s < threshold_lo
			n_lo = mask_lo.sum()
			if n_lo > 0:
				if xi > 1e-6:
					u = rng.uniform(0, 1, size=n_lo)
					gp_lo = threshold_lo - (1.0 / xi) * ((1 - u) ** (-xi) - 1)
				else:
					gp_lo = threshold_lo - rng.exponential(1.0, size=n_lo)
				out[mask_lo] = gp_lo
		return out

	def _zero_inflated_continuous(self, s, signal, config, rng):
		T = len(signal)
		zero_prob_raw = _causal_bounded_state(T, rng, 0.005)
		zp_lo, zp_hi = config.zic_zero_prob_range
		pi_t = zp_lo + (zp_hi - zp_lo) * (zero_prob_raw + 1.0) / 2.0
		zero_mask = rng.random(T) < pi_t

		# Non-negative warp for positive values
		positive = np.log1p(np.exp(np.clip(s, -20, 20)))  # softplus
		out = positive.copy()
		out[zero_mask] = 0.0
		return out

	def _rectifier(self, s, signal, config, rng):
		mode = config.rect_mode
		if mode == "random":
			mode = rng.choice(["relu", "abs", "min_max"])

		if mode == "relu":
			floor = rng.uniform(-1.0, 1.0)
			return np.maximum(s, floor)
		elif mode == "abs":
			level = rng.uniform(-1.0, 1.0)
			return np.abs(s - level)
		else:  # min_max
			s2 = 1.5 * _causal_bounded_state(len(s), rng, 0.05)
			if rng.random() < 0.5:
				return np.maximum(s, s2)
			else:
				return np.minimum(s, s2)


# ============================================================
# 15. SCALE / OFFSET MODULE
# ============================================================

class ScaleOffsetModule:
	"""
    Semantic-safe affine transform.

    Accepts SignalProperties and restricts the affine for count/non-negative
    branches so that the `integer_valued` and `non_negative` flags are
    preserved by construction rather than destroyed and then repaired
    post-hoc. This eliminates the single largest distribution/label
    mismatch in the pre-fix generator, where ~85% of count rows ended up
    as scaled floats with the integer_valued flag cleared downstream.
    """

	def __call__(
			self, signal: np.ndarray, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
			props: "SignalProperties" = None,
	) -> np.ndarray:
		if props is None:
			props = SignalProperties()

		if rng.random() > config.scale_offset_prob:
			if metadata is not None:
				metadata["scale"] = 1.0
				metadata["offset"] = 0.0
				metadata["scale_offset_regime"] = "skipped"
			return signal

		# ── Integer-valued branch: identity or integer-preserving affine ──
		if props.integer_valued:
			# Keep scale=1 most of the time; allow small integer scale for
			# "base unit" diversity (e.g. counts reported in units of 10).
			if rng.random() < 0.90:
				scale = 1.0
			else:
				scale = float(rng.integers(2, 6))  # 2, 3, 4, 5
			# Never flip sign on non-negative counts.
			if not props.non_negative and rng.random() < config.negative_scale_prob:
				scale = -scale
			# Offset stays zero for non-negative counts; small integer offset
			# for general integer signals.
			if props.non_negative or rng.random() < 0.7:
				offset = 0.0
			else:
				offset = float(rng.integers(-10, 11))
			regime = "integer_safe"

		# ── Non-negative continuous branch: positive scale, non-neg offset ──
		elif props.non_negative:
			log_scale = rng.uniform(*config.scale_log_range)
			scale = 10.0 ** log_scale  # no sign flip — preserves non-negativity
			if rng.random() < 0.5:
				offset = 0.0  # preserve zero-floor outright
			else:
				sig_std = float(np.std(_calibration_view(signal, config))) + 1e-12
				offset_log = rng.uniform(*config.offset_log_range)
				offset = sig_std * 10.0 ** offset_log  # positive offset only
			regime = "nonneg_safe"

		# ── General branch: original behaviour ──
		else:
			log_scale = rng.uniform(*config.scale_log_range)
			scale = 10.0 ** log_scale
			if rng.random() < config.negative_scale_prob:
				scale = -scale

			sig_std = float(np.std(_calibration_view(signal, config))) + 1e-12
			if config.offset_mode == "relative":
				offset_log = rng.uniform(*config.offset_log_range)
				offset = sig_std * 10.0 ** offset_log * rng.choice([-1.0, 1.0])
			elif config.offset_mode == "absolute":
				offset = rng.uniform(*config.offset_abs_range)
			elif config.offset_mode == "zero":
				offset = 0.0
			else:  # random
				if rng.random() < 0.5:
					offset_log = rng.uniform(*config.offset_log_range)
					offset = sig_std * 10.0 ** offset_log * rng.choice([-1.0, 1.0])
				else:
					offset = rng.uniform(*config.offset_abs_range)
			regime = "general"

		if metadata is not None:
			metadata["scale"] = float(scale)
			metadata["offset"] = float(offset)
			metadata["scale_offset_regime"] = regime

		return signal * scale + offset


# ============================================================
# 16. OBSERVATION LAYER (23 composable effects in 5 phases)
# ============================================================

class ObservationModule:
	"""
    23 composable sensor/measurement effects in 5 phases:
    Phase 1: Signal-path (bias drift, gain drift, baseline wander, echo)
    Phase 2: Noise (families, burst, spikes, transient outliers)
    Phase 3: Sensor/ADC (clipping, quantization, wrap-around, censoring)
    Phase 4: Transmission (stuck, dropout, duplicate, jitter, polarity)
    Phase 5: Post-processing (aggregation, smoothing, rounding, resolution, calibration, permanent shift)
    """

	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator, noise_var_mult: np.ndarray = None,
			lrd_vol_mult: np.ndarray = None, metadata: dict = None,
			props: SignalProperties = None,
	) -> np.ndarray:
		"""
        Apply observation effects respecting SignalProperties constraints.

        Gating rules:
          non_negative:
            - additive effects (noise, bias, wander, spikes) → clamp to 0 after
            - skip: polarity errors
            - permanent shift forced multiplicative
          integer_valued:
            - skip: gain drift (smooth), lossy smoothing, soft clipping
            - round to int at the very end
          bounded:
            - noise std scaled to ~10% of bound range
            - skip: wrap-around, permanent shift
            - clamp to [lo, hi] at end
          sparse:
            - skip: lossy smoothing, aggregation (mean)
            - dropout forced to "zero" or "nan" (not forward-fill)
            - baseline wander amplitude halved
          high_dynamic_range:
            - quantization forced to log mode
            - skip: hard percentile clipping
          NaN dropout is applied last in Phase 4 so subsequent effects
            don't crash on NaN. Phase 5 effects guard against NaN.
        """
		profile_name = "legacy"
		profile_mode = str(getattr(config, "observation_profile_mode", "legacy"))
		if profile_mode == "random":
			profile_name = _weighted_choice(config.observation_profile_weights, rng)
		elif profile_mode == "fixed":
			profile_name = str(config.observation_profile_fixed)
		if profile_name != "legacy":
			row_config = copy(config)
			for field_name, value in config.observation_profiles[profile_name].items():
				setattr(row_config, field_name, value)
			config = row_config

		# Resolve and record the actual family once per row.
		if config.obs_noise_family == "random":
			if profile_name == "legacy":
				config = copy(config)
			config.obs_noise_family = _weighted_choice(config.obs_noise_family_weights, rng)
		if metadata is not None:
			metadata["observation_profile"] = profile_name
			metadata["observation_noise_family"] = str(config.obs_noise_family)

		if props is None:
			props = SignalProperties()

		out = signal.copy()
		active_effects = []

		# ── Phase 1: Signal-path ──
		if config.obs_bias_drift_enabled and rng.random() < config.obs_bias_drift_prob:
			out = self._bias_drift(out, T, config, rng)
			active_effects.append("bias_drift")

		if (config.obs_gain_drift_enabled
				and not props.integer_valued  # gain drift destroys integers
				and rng.random() < config.obs_gain_drift_prob):
			out = self._gain_drift(out, T, config, rng)
			active_effects.append("gain_drift")

		if config.obs_baseline_wander_enabled and rng.random() < config.obs_baseline_wander_prob:
			if props.sparse:
				# Halve wander amplitude for sparse signals
				saved = config.obs_baseline_wander_B_range
				lo, hi = saved
				config.obs_baseline_wander_B_range = (lo * 0.5, hi * 0.5)
				out = self._baseline_wander(out, T, config, rng)
				config.obs_baseline_wander_B_range = saved
			else:
				out = self._baseline_wander(out, T, config, rng)
			active_effects.append("baseline_wander")

		if config.obs_echo_enabled and rng.random() < config.obs_echo_prob:
			out = self._echo(out, T, config, rng)
			active_effects.append("echo")

		# Clamp after Phase 1 additive effects
		if props.non_negative:
			out = np.maximum(out, 0.0)

		# ── Phase 2: Noise ──
		if props.bounded:
			# Scale noise to ~10% of bound range to keep most values in bounds
			bound_range = abs(props.bound_hi - props.bound_lo)
			saved_snr = config.obs_noise_snr_range
			# Higher SNR = less noise. Ensure noise std < 10% of range.
			config.obs_noise_snr_range = (max(saved_snr[0], 15.0), saved_snr[1])
			out = self._noise(out, T, config, rng, noise_var_mult, lrd_vol_mult)
			config.obs_noise_snr_range = saved_snr
		else:
			out = self._noise(out, T, config, rng, noise_var_mult, lrd_vol_mult)
		active_effects.append("noise")

		# Clamp after noise for non-negative / bounded
		if props.non_negative:
			out = np.maximum(out, 0.0)
		if props.bounded:
			out = np.clip(out, props.bound_lo, props.bound_hi)

		if config.obs_burst_noise_enabled and rng.random() < config.obs_burst_noise_prob:
			out = self._burst_noise(out, T, config, rng)
			active_effects.append("burst_noise")
			if props.non_negative:
				out = np.maximum(out, 0.0)

		if config.obs_spike_enabled and rng.random() < config.obs_spike_prob:
			if props.non_negative:
				# Force positive-only spikes
				saved_bias = config.obs_spike_direction_bias_range
				config.obs_spike_direction_bias_range = (0.85, 1.0)
				out = self._spikes(out, T, config, rng)
				config.obs_spike_direction_bias_range = saved_bias
			elif props.bounded:
				# Skip spikes for bounded data — would break bounds
				pass
			else:
				out = self._spikes(out, T, config, rng)
			active_effects.append("spikes")

		if config.obs_transient_enabled and rng.random() < config.obs_transient_prob:
			if not props.bounded:  # skip for bounded data
				out = self._transient_outliers(out, T, config, rng)
				active_effects.append("transient_outliers")
				if props.non_negative:
					out = np.maximum(out, 0.0)

		# ── Phase 3: Sensor/ADC ──
		if (config.obs_clipping_enabled
				and not props.high_dynamic_range  # don't clip HDR signals
				and not props.bounded  # already bounded
				and rng.random() < config.obs_clipping_prob):
			if props.integer_valued:
				# Only hard clipping for integers (soft clipping destroys them)
				saved_mode = config.obs_clip_mode
				config.obs_clip_mode = "hard"
				out = self._clipping(out, T, config, rng)
				config.obs_clip_mode = saved_mode
			else:
				out = self._clipping(out, T, config, rng)
			active_effects.append("clipping")

		if config.obs_quantization_enabled and rng.random() < config.obs_quantization_prob:
			if props.integer_valued:
				pass  # already discrete — skip quantization
			elif props.high_dynamic_range:
				# Force log quantization for HDR signals
				saved_mode = config.obs_quant_mode
				config.obs_quant_mode = "log"
				out = self._quantization(out, config, rng)
				config.obs_quant_mode = saved_mode
				active_effects.append("quantization")
			else:
				out = self._quantization(out, config, rng)
				active_effects.append("quantization")

		if (config.obs_wrap_enabled
				and not props.bounded  # wrapping bounded data is nonsensical
				and not props.non_negative  # wrapping non-negative often produces garbage
				and rng.random() < config.obs_wrap_prob):
			out = self._wrap_around(out, config, rng)
			active_effects.append("wrap_around")

		if config.obs_censoring_enabled and rng.random() < config.obs_censoring_prob:
			out = self._censoring(out, config, rng)
			active_effects.append("censoring")
			if props.non_negative:
				out = np.maximum(out, 0.0)

		# ── Phase 4: Transmission/storage ──
		if config.obs_stuck_enabled and rng.random() < config.obs_stuck_prob:
			if props.non_negative:
				# Avoid stuck modes that produce negative sentinels
				saved_weights = config.obs_stuck_mode_weights
				config.obs_stuck_mode_weights = {
					"last_value": 0.45, "zero": 0.25, "railed": 0.20, "drift": 0.10,
					"sentinel": 0.0,  # skip sentinels like -9999
				}
				out = self._stuck_sensor(out, T, config, rng)
				config.obs_stuck_mode_weights = saved_weights
			else:
				out = self._stuck_sensor(out, T, config, rng)
			active_effects.append("stuck")

		# Dropout: determine mode respecting constraints, apply NaN dropout last
		dropout_requested = (config.obs_dropout_enabled
							 and rng.random() < config.obs_dropout_prob)
		if dropout_requested:
			if props.sparse:
				# Forward-fill would destroy sparsity structure
				saved_weights = config.obs_dropout_mode_weights
				config.obs_dropout_mode_weights = {
					"zero": 0.40, "nan": 0.60, "forward_fill": 0.0, "interpolated": 0.0,
				}
				out = self._dropout(out, T, config, rng)
				config.obs_dropout_mode_weights = saved_weights
			else:
				out = self._dropout(out, T, config, rng)
			active_effects.append("dropout")

		if config.obs_duplicate_enabled and rng.random() < config.obs_duplicate_prob:
			out = self._duplicate_values(out, T, config, rng)
			active_effects.append("duplicate")

		if config.obs_jitter_enabled and rng.random() < config.obs_jitter_prob:
			out = self._jitter(out, T, config, rng)
			active_effects.append("jitter")

		if (config.obs_polarity_enabled
				and not props.non_negative  # flipping sign of positive data is nonsensical
				and not props.bounded  # flipping bounded data breaks bounds
				and rng.random() < config.obs_polarity_prob):
			out = self._polarity_errors(out, T, config, rng)
			active_effects.append("polarity")

		# ── Phase 5: Post-processing ──
		# Guard all Phase 5 effects against NaN from dropout
		if (config.obs_aggregation_enabled
				and not props.sparse  # aggregation destroys sparsity
				and not props.integer_valued  # mean aggregation destroys count semantics
				and rng.random() < config.obs_aggregation_prob):
			out = self._aggregation(out, T, config, rng)
			active_effects.append("aggregation")

		if (config.obs_smoothing_enabled
				and not props.sparse  # smoothing destroys sparsity
				and not props.integer_valued  # smoothing destroys integers
				and rng.random() < config.obs_smoothing_prob):
			out = self._lossy_smoothing(out, T, config, rng)
			active_effects.append("smoothing")

		if (config.obs_rounding_enabled
				and not props.integer_valued  # already discrete; human rounding flattens counts
				and rng.random() < config.obs_rounding_prob):
			out = self._human_rounding(out, config, rng)
			active_effects.append("rounding")

		if (config.obs_resolution_change_enabled
				and not props.integer_valued  # already discrete
				and rng.random() < config.obs_resolution_change_prob):
			out = self._resolution_change(out, T, config, rng)
			active_effects.append("resolution_change")

		if config.obs_calibration_enabled and rng.random() < config.obs_calibration_prob:
			out = self._calibration_artifacts(out, T, config, rng)
			active_effects.append("calibration")
			if props.non_negative:
				out = np.maximum(out, 0.0)

		if (config.obs_permanent_shift_enabled
				and not props.bounded  # shift breaks bounds
				and rng.random() < config.obs_permanent_shift_prob):
			if props.non_negative:
				# Force multiplicative shift to preserve non-negativity
				saved_mode = config.obs_permanent_shift_mode
				config.obs_permanent_shift_mode = "multiplicative"
				out = self._permanent_shift(out, T, config, rng)
				config.obs_permanent_shift_mode = saved_mode
			else:
				out = self._permanent_shift(out, T, config, rng)
			active_effects.append("permanent_shift")

		# ── Final enforcement ──
		nan_mask = np.isnan(out)

		if props.integer_valued:
			finite_mask = ~nan_mask
			out[finite_mask] = np.round(out[finite_mask])

		if props.non_negative:
			finite_mask = ~nan_mask
			out[finite_mask] = np.maximum(out[finite_mask], 0.0)

		if props.bounded:
			finite_mask = ~nan_mask
			out[finite_mask] = np.clip(out[finite_mask], props.bound_lo, props.bound_hi)

		if metadata is not None:
			metadata["active_obs_effects"] = active_effects

		return out

	# ── Phase 1 effects ──

	def _bias_drift(self, signal, T, cfg, rng):
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		B = rng.uniform(*cfg.obs_bias_drift_B_range) * sig_std
		bias = B * _causal_bounded_state(T, rng, cfg.obs_bias_drift_L)
		return signal + bias

	def _gain_drift(self, signal, T, cfg, rng):
		mode = cfg.obs_gain_drift_mode
		if mode == "random":
			mode = rng.choice(["smooth", "step", "periodic_reset"])

		if mode == "step":
			expected_per_context = float(rng.integers(1, 4))
			hazard = min(1.0, expected_per_context / max(int(cfg.C), 1))
			events = rng.random(T) < hazard
			events[0] = False
			factors = np.ones(T)
			factors[events] = rng.uniform(*cfg.obs_gain_step_magnitude_range, size=int(events.sum()))
			gain = np.cumprod(factors)
			return signal * gain
		elif mode == "periodic_reset":
			interval = _inclusive_int(rng, cfg.obs_gain_reset_interval_range)
			raw = _causal_bounded_state(T, rng, cfg.obs_gain_drift_L)
			lo, hi = cfg.obs_gain_drift_range
			gain = lo + (hi - lo) * (raw + 1.0) / 2.0
			# Reset to 1.0 periodically
			for t in range(0, T, interval):
				window = min(5, T - t)
				if window > 0:
					alpha = np.arange(1, window + 1) / (window + 1)
					gain[t:t + window] = (1 - alpha) * 1.0 + alpha * gain[t:t + window]
			return signal * gain
		else:  # smooth
			raw = _causal_bounded_state(T, rng, cfg.obs_gain_drift_L)
			lo, hi = cfg.obs_gain_drift_range
			gain = lo + (hi - lo) * (raw + 1.0) / 2.0
			return signal * gain

	def _baseline_wander(self, signal, T, cfg, rng):
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		B = rng.uniform(*cfg.obs_baseline_wander_B_range) * sig_std
		wander = B * _causal_bounded_state(T, rng, cfg.obs_baseline_wander_L)
		return signal + wander

	def _echo(self, signal, T, cfg, rng):
		out = signal.copy()
		n_echoes = _inclusive_int(rng, cfg.obs_echo_n_range)
		for _ in range(n_echoes):
			delay = _inclusive_int(rng, cfg.obs_echo_delay_range)
			alpha = rng.uniform(*cfg.obs_echo_alpha_range)
			if delay < T:
				out[delay:] += alpha * signal[:T - delay]
		return out

	# ── Phase 2 effects ──

	def _noise(self, signal, T, cfg, rng, noise_var_mult, lrd_vol_mult):
		if str(getattr(cfg, "obs_noise_power_reference", "context")) == "full_series":
			ref_signal = np.asarray(signal, dtype=float)
		else:
			C_ref = int(np.clip(int(getattr(cfg, "C", T)), 1, T))
			ref_signal = np.asarray(signal[:C_ref], dtype=float)
		finite_ref = ref_signal[np.isfinite(ref_signal)]
		sig_power = (float(np.mean(np.square(finite_ref))) if finite_ref.size else 0.0) + 1e-12
		snr_db = rng.uniform(*cfg.obs_noise_snr_range)
		noise_power = sig_power / (10 ** (snr_db / 10))
		base_std = np.sqrt(noise_power)

		std_array = np.full(T, base_std)
		if noise_var_mult is not None:
			std_array *= np.sqrt(noise_var_mult)
		if lrd_vol_mult is not None:
			std_array *= lrd_vol_mult

		if cfg.obs_noise_family == "random":
			family_name = _weighted_choice(cfg.obs_noise_family_weights, rng)
		else:
			family_name = cfg.obs_noise_family
		family = NoiseFamilyType(family_name)

		if family == NoiseFamilyType.GAUSSIAN:
			noise = rng.normal(0, 1, size=T) * std_array

		elif family == NoiseFamilyType.STUDENT_T:
			df = rng.uniform(*cfg.obs_student_df_range)
			noise = rng.standard_t(df, size=T)
			if df > 2:
				noise /= np.sqrt(df / (df - 2))
			noise *= std_array

		elif family == NoiseFamilyType.LAPLACE:
			noise = rng.laplace(0, 1.0 / np.sqrt(2), size=T) * std_array

		elif family == NoiseFamilyType.HETEROSCEDASTIC_GAUSSIAN:
			var_env = _causal_bounded_state(T, rng, cfg.obs_hetero_L)
			lo_r, hi_r = cfg.obs_hetero_var_ratio_range
			var_ratio = lo_r + (hi_r - lo_r) * (var_env + 1.0) / 2.0
			noise = rng.normal(0, 1, size=T) * std_array * np.sqrt(var_ratio)

		elif family == NoiseFamilyType.CAUCHY_MIXTURE:
			contamination = rng.uniform(*cfg.obs_cauchy_contamination_range)
			gauss = rng.normal(0, 1, size=T)
			cauchy = rng.standard_cauchy(size=T) * cfg.obs_cauchy_scale
			mask = rng.random(T) < contamination
			noise = np.where(mask, cauchy, gauss) * std_array

		elif family == NoiseFamilyType.COLORED_AR1:
			rho = rng.uniform(*cfg.obs_colored_noise_rho_range)
			white = rng.normal(0, 1, size=T)
			colored = _colored_ar1(rho, white)
			noise = colored * std_array

		elif family == NoiseFamilyType.SKEW_NORMAL:
			alpha_sn = rng.uniform(*cfg.obs_skew_alpha_range)
			delta = alpha_sn / np.sqrt(1 + alpha_sn ** 2)
			z1 = np.abs(rng.normal(0, 1, size=T))
			z2 = rng.normal(0, 1, size=T)
			noise = (delta * z1 + np.sqrt(1 - delta ** 2) * z2) * std_array
		else:
			noise = rng.normal(0, 1, size=T) * std_array

		return signal + noise

	def _burst_noise(self, signal, T, cfg, rng):
		out = signal.copy()
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		t = 0
		while t < T:
			if rng.random() < cfg.obs_burst_noise_onset_rate:
				burst_len = _inclusive_int(rng, cfg.obs_burst_noise_len_range)
				mult = rng.uniform(*cfg.obs_burst_noise_var_mult_range)
				end = min(t + burst_len, T)
				out[t:end] += rng.normal(0, sig_std * np.sqrt(mult), size=end - t)
				t = end
			else:
				t += 1
		return out

	def _spikes(self, signal, T, cfg, rng):
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		out = signal.copy()

		if cfg.obs_spike_rate_time_varying:
			rate_raw = _causal_bounded_state(T, rng, 0.005)
			lo_r, hi_r = cfg.obs_spike_rate_range
			spike_rate = lo_r + (hi_r - lo_r) * (rate_raw + 1.0) / 2.0
		else:
			spike_rate = np.full(T, rng.uniform(*cfg.obs_spike_rate_range))

		spike_mask = rng.random(T) < spike_rate
		n_spikes = spike_mask.sum()
		if n_spikes == 0:
			return out

		lo_mag, hi_mag = cfg.obs_spike_magnitude_range
		magnitudes = rng.uniform(lo_mag, hi_mag, size=n_spikes) * sig_std
		direction_bias = rng.uniform(*cfg.obs_spike_direction_bias_range)
		signs = np.where(rng.random(n_spikes) < direction_bias, 1.0, -1.0)

		spike_values = magnitudes * signs
		spike_indices = np.where(spike_mask)[0]

		# Multi-step decay for some spikes
		use_decay = (cfg.obs_spike_decay_enabled
					 and rng.random() < cfg.obs_spike_decay_prob)

		if use_decay:
			half_life = _inclusive_int(rng, cfg.obs_spike_decay_halflife_range)
			tau = half_life / np.log(2)
			for i, idx in enumerate(spike_indices):
				out[idx] += spike_values[i]
				decay_len = min(int(half_life * 4), T - idx - 1)
				if decay_len > 0:
					dt = np.arange(1, decay_len + 1, dtype=float)
					end = idx + 1 + decay_len
					out[idx + 1:end] += spike_values[i] * np.exp(-dt / max(tau, 1))
		else:
			out[spike_mask] += spike_values

		return out

	def _transient_outliers(self, signal, T, cfg, rng):
		out = signal.copy()
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		expected_n = cfg.obs_transient_rate_per_1000 * T / 1000.0
		n_events = rng.poisson(expected_n)
		if n_events == 0:
			return out

		for _ in range(n_events):
			duration = _inclusive_int(rng, cfg.obs_transient_duration_range)
			magnitude = rng.uniform(*cfg.obs_transient_magnitude_range) * sig_std
			if rng.random() < 0.5:
				magnitude = -magnitude
			start = rng.integers(0, max(T - duration, 1))
			end = min(start + duration, T)
			ramp = _inclusive_int(rng, cfg.obs_transient_ramp_steps_range)

			out[start:end] += magnitude
			# Ramp in
			ramp_in = min(ramp, end - start)
			if ramp_in > 0:
				alpha = np.arange(1, ramp_in + 1) / (ramp + 1)
				out[start:start + ramp_in] = signal[start:start + ramp_in] + magnitude * alpha
			# Ramp out
			ramp_out = min(ramp, end - start)
			if ramp_out > 0:
				alpha = np.arange(1, ramp_out + 1) / (ramp + 1)
				out[end - ramp_out:end] = signal[end - ramp_out:end] + magnitude * (1 - alpha[::-1])
		return out

	# ── Phase 3 effects ──

	def _clipping(self, signal, T, cfg, rng):
		mode = cfg.obs_clip_mode
		if mode == "random":
			mode = rng.choice(["hard", "soft", "asymmetric"])

		pct = rng.uniform(*cfg.obs_clip_percentile_range)
		finite = _finite_calibration_view(signal, cfg)
		if len(finite) < 2:
			return signal

		if mode == "soft":
			gain = rng.uniform(*cfg.obs_soft_clip_gain_range)
			center = np.nanmedian(finite)
			sig_range = np.percentile(finite, 100 - pct) - np.percentile(finite, pct)
			return center + (sig_range / 2) * np.tanh(gain * (signal - center) / (sig_range / 2 + 1e-12))
		elif mode == "asymmetric":
			lo_pct = rng.uniform(0.5, pct)
			hi_pct = rng.uniform(0.5, pct)
			lo = np.percentile(finite, lo_pct)
			hi = np.percentile(finite, 100 - hi_pct)
			return np.clip(signal, lo, hi)
		else:  # hard
			lo = np.percentile(finite, pct)
			hi = np.percentile(finite, 100 - pct)
			return np.clip(signal, lo, hi)

	def _quantization(self, signal, cfg, rng):
		mode = cfg.obs_quant_mode
		if mode == "random":
			mode = rng.choice(["uniform", "log", "dead_zone"])

		n_levels = _inclusive_int(rng, cfg.obs_quant_levels_range)
		finite = _finite_calibration_view(signal, cfg)
		if len(finite) < 2:
			return signal
		sig_min, sig_max = np.min(finite), np.max(finite)
		sig_range = sig_max - sig_min + 1e-12

		if mode == "log":
			# mu-law companding
			mu = 255.0
			centered = (signal - sig_min) / sig_range * 2 - 1  # [-1, 1]
			compressed = np.sign(centered) * np.log1p(mu * np.abs(centered)) / np.log1p(mu)
			delta = 2.0 / n_levels
			quantized = np.round(compressed / delta) * delta
			# Expand back
			expanded = np.sign(quantized) * (1.0 / mu) * ((1 + mu) ** np.abs(quantized) - 1)
			return (expanded + 1) / 2 * sig_range + sig_min
		elif mode == "dead_zone":
			width = rng.uniform(*cfg.obs_quant_dead_zone_width_range) * sig_range
			center = (sig_min + sig_max) / 2
			out = signal.copy()
			dead = np.abs(signal - center) < width / 2
			out[dead] = center
			# Quantize the rest
			delta = sig_range / n_levels
			non_dead = ~dead
			out[non_dead] = np.round((signal[non_dead] - sig_min) / delta) * delta + sig_min
			return out
		else:  # uniform
			delta = sig_range / n_levels
			return np.round((signal - sig_min) / delta) * delta + sig_min

	def _wrap_around(self, signal, cfg, rng):
		bits = _inclusive_int(rng, cfg.obs_wrap_bits_range)
		threshold = 2 ** bits
		signed = rng.random() < cfg.obs_wrap_signed_prob

		# Shift signal to start near 0
		ref = _finite_calibration_view(signal, cfg)
		shifted = signal - (float(np.min(ref)) if ref.size else 0.0)
		if signed:
			half = threshold / 2
			return ((shifted + half) % threshold) - half
		else:
			return shifted % threshold

	def _censoring(self, signal, cfg, rng):
		mode = cfg.obs_censor_mode
		if mode == "random":
			mode = rng.choice(["left", "right", "both"])

		pct = rng.uniform(*cfg.obs_censor_percentile_range)
		out = signal.copy()
		finite = _finite_calibration_view(signal, cfg)
		if len(finite) < 2:
			return out

		if mode in ("left", "both"):
			lo = np.percentile(finite, pct)
			finite_mask = np.isfinite(out)
			out[finite_mask] = np.maximum(out[finite_mask], lo)
		if mode in ("right", "both"):
			hi = np.percentile(finite, 100 - pct)
			finite_mask = np.isfinite(out)
			out[finite_mask] = np.minimum(out[finite_mask], hi)
		return out

	# ── Phase 4 effects ──

	def _stuck_sensor(self, signal, T, cfg, rng):
		out = signal.copy()
		finite_ref = _finite_calibration_view(signal, cfg)
		rail_lo = float(np.min(finite_ref)) if len(finite_ref) else 0.0
		rail_hi = float(np.max(finite_ref)) if len(finite_ref) else 0.0
		calibration_std = float(np.std(finite_ref)) + 1e-12 if len(finite_ref) else 1.0
		n_seg = _inclusive_int(rng, cfg.obs_stuck_n_segments_range)
		mode = cfg.obs_stuck_mode
		if mode == "random":
			mode = _weighted_choice(cfg.obs_stuck_mode_weights, rng)

		for _ in range(n_seg):
			duration = _inclusive_int(rng, cfg.obs_stuck_duration_range)
			duration = min(duration, T // 3)
			start = rng.integers(0, max(T - duration, 1))
			end = min(start + duration, T)

			if mode == "zero":
				out[start:end] = 0.0
			elif mode == "sentinel":
				val = rng.choice(cfg.obs_stuck_sentinel_values)
				out[start:end] = val
			elif mode == "railed":
				val = rail_hi if rng.random() < 0.5 else rail_lo
				out[start:end] = val
			elif mode == "drift":
				base_val = out[start]
				drift_rate = rng.uniform(-0.01, 0.01) * calibration_std
				out[start:end] = base_val + drift_rate * np.arange(0, end - start)
			else:  # last_value
				out[start:end] = out[start]
		return out

	def _dropout(self, signal, T, cfg, rng):
		out = signal.copy()
		mode = cfg.obs_dropout_mode
		if mode == "random":
			mode = _weighted_choice(cfg.obs_dropout_mode_weights, rng)

		# Build dropout mask (bursts)
		drop_mask = np.zeros(T, dtype=bool)
		t = 0
		while t < T:
			if rng.random() < cfg.obs_dropout_burst_rate:
				burst_len = _inclusive_int(rng, cfg.obs_dropout_burst_len_range)
				end = min(t + burst_len, T)
				drop_mask[t:end] = True
				t = end
			else:
				t += 1

		# Periodic dropout
		if cfg.obs_dropout_periodic_enabled and rng.random() < cfg.obs_dropout_periodic_prob:
			period = _inclusive_int(rng, cfg.obs_dropout_periodic_period_range)
			dur = _inclusive_int(rng, cfg.obs_dropout_periodic_duration_range)
			for start in range(0, T, period):
				drop_mask[start:min(start + dur, T)] = True

		if not drop_mask.any():
			return out

		if mode == "zero":
			out[drop_mask] = 0.0
		elif mode == "nan":
			out = out.astype(float)
			out[drop_mask] = np.nan
		elif mode == "forward_fill":
			indices = np.where(drop_mask)[0]
			if len(indices) > 0:
				# Set dropped values to NaN, then forward-fill
				out[indices] = np.nan
				# Find last valid value for each position
				valid_mask = ~np.isnan(out)
				if valid_mask[0] == False:
					out[0] = 0.0
					valid_mask[0] = True
				# Use pandas-free forward fill: accumulate last valid index
				idx = np.where(valid_mask, np.arange(T), 0)
				np.maximum.accumulate(idx, out=idx)
				out = out[idx]
		elif mode == "interpolated":
			valid = ~drop_mask
			if valid.sum() >= 2:
				t_valid = np.where(valid)[0]
				out = np.interp(np.arange(T), t_valid, out[t_valid])
		return out

	def _duplicate_values(self, signal, T, cfg, rng):
		out = signal.copy()
		# Decide which positions trigger duplication (vectorised)
		dup_mask = rng.random(T - 1) < cfg.obs_duplicate_rate
		dup_indices = np.where(dup_mask)[0]
		for t in dup_indices:
			n_dup = _inclusive_int(rng, cfg.obs_duplicate_count_range)
			end = min(t + n_dup, T)
			out[t + 1:end] = out[t]
		return out

	def _jitter(self, signal, T, cfg, rng):
		mode = cfg.obs_jitter_mode
		if mode == "random":
			mode = rng.choice(["iid", "linear_drift"])

		t_nominal = np.arange(T, dtype=float)

		if mode == "linear_drift":
			drift_rate = rng.uniform(*cfg.obs_jitter_linear_drift_rate_range)
			jitter = drift_rate * t_nominal
			jitter += rng.normal(0, cfg.obs_jitter_std_steps * 0.2, size=T)
		else:  # iid
			jitter = rng.normal(0, cfg.obs_jitter_std_steps, size=T)

		jitter[0] = 0
		jitter[-1] = 0
		t_jittered = np.clip(t_nominal + jitter, 0, T - 1)
		# Sample the latent signal at the jittered observation timestamps. Sorting
		# timestamps without applying the same permutation to values breaks the
		# time/value correspondence when samples cross. np.interp accepts query
		# points in arbitrary order, so no sorting is needed here.
		return np.interp(t_jittered, t_nominal, signal)

	def _polarity_errors(self, signal, T, cfg, rng):
		out = signal.copy()
		t = 0
		while t < T:
			if rng.random() < cfg.obs_polarity_error_rate:
				burst_len = _inclusive_int(rng, cfg.obs_polarity_burst_len_range)
				end = min(t + burst_len, T)
				out[t:end] = -out[t:end]
				t = end
			else:
				t += 1
		return out

	# ── Phase 5 effects ──

	def _aggregation(self, signal, T, cfg, rng):
		out = signal.copy()
		frac = rng.uniform(*cfg.obs_agg_fraction_range)
		window = _inclusive_int(rng, cfg.obs_agg_window_range)
		agg_len = int(T * frac)

		# Usually aggregate the "old" (start) part
		if rng.random() < 0.7:
			start, end = 0, agg_len
		else:
			start = rng.integers(0, max(T - agg_len, 1))
			end = min(start + agg_len, T)

		for t in range(start, end, window):
			block_end = min(t + window, end)
			block = out[t:block_end]
			if np.any(np.isfinite(block)):
				block_mean = np.nanmean(block)
				finite_mask = np.isfinite(out[t:block_end])
				out[t:block_end][finite_mask] = block_mean
		return out

	def _lossy_smoothing(self, signal, T, cfg, rng):
		window = _inclusive_int(rng, cfg.obs_smooth_window_range)
		out = signal.copy()
		nan_mask = np.isnan(signal)
		if nan_mask.all():
			return out
		if rng.random() < 0.5:
			# EMA — skip NaN positions
			alpha = 2.0 / (window + 1)
			for t in range(1, T):
				if nan_mask[t]:
					continue
				prev = out[t - 1] if not nan_mask[t - 1] else signal[t]
				out[t] = alpha * signal[t] + (1 - alpha) * prev
		else:
			# SMA — only smooth non-NaN regions
			finite = ~nan_mask
			if finite.sum() >= window:
				kernel = np.ones(window) / window
				smoothed = np.convolve(np.where(finite, signal, 0), kernel, mode="same")
				count = np.convolve(finite.astype(float), kernel, mode="same")
				valid = count > 0.5
				out[valid & finite] = smoothed[valid & finite] / count[valid & finite]
		return out

	def _human_rounding(self, signal, cfg, rng):
		finite = _finite_calibration_view(signal, cfg)
		if len(finite) < 2:
			return signal
		sig_range = np.max(finite) - np.min(finite) + 1e-12
		target_levels = rng.integers(10, 200)
		ideal_factor = sig_range / target_levels
		# Pick nearest "nice" factor
		factors = np.array(cfg.obs_rounding_factors, dtype=float)
		idx = np.argmin(np.abs(factors - ideal_factor))
		R = factors[idx]
		if R < 1e-10:
			R = 1.0
		return np.round(signal / R) * R

	def _resolution_change(self, signal, T, cfg, rng):
		out = signal.copy()
		cp = rng.integers(T // 4, 3 * T // 4)
		coarse_levels = _inclusive_int(rng, cfg.obs_resolution_coarse_levels_range)
		fine_levels = _inclusive_int(rng, cfg.obs_resolution_fine_levels_range)

		finite = _finite_calibration_view(signal, cfg)
		if len(finite) < 2:
			return out
		sig_min, sig_max = np.min(finite), np.max(finite)
		sig_range = sig_max - sig_min + 1e-12
		if rng.random() < 0.5:
			delta1, delta2 = sig_range / coarse_levels, sig_range / fine_levels
			split = cp
		else:
			delta1, delta2 = sig_range / fine_levels, sig_range / coarse_levels
			split = cp

		out[:split] = np.round((signal[:split] - sig_min) / delta1) * delta1 + sig_min
		out[split:] = np.round((signal[split:] - sig_min) / delta2) * delta2 + sig_min
		return out

	def _calibration_artifacts(self, signal, T, cfg, rng):
		out = signal.copy()
		interval = _inclusive_int(rng, cfg.obs_cal_interval_range)
		pattern_len = _inclusive_int(rng, cfg.obs_cal_pattern_len_range)
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		magnitude = rng.uniform(*cfg.obs_cal_magnitude_range) * sig_std
		pattern = np.zeros(pattern_len)
		pattern[: pattern_len // 2] = magnitude
		pattern[pattern_len // 2:] = -magnitude * 0.3

		for t in range(0, T, interval):
			for p_idx in range(pattern_len):
				if t + p_idx < T:
					out[t + p_idx] += pattern[p_idx]
		return out

	def _permanent_shift(self, signal, T, cfg, rng):
		out = signal.copy()
		sig_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
		n_shifts = _inclusive_int(rng, cfg.obs_permanent_shift_n_range)

		for _ in range(n_shifts):
			cp = rng.integers(T // 10, T - T // 10)
			mode = cfg.obs_permanent_shift_mode
			if mode == "random":
				mode = "additive" if rng.random() < 0.6 else "multiplicative"

			if mode == "additive":
				mag = rng.uniform(*cfg.obs_permanent_shift_magnitude_range) * sig_std
				if rng.random() < 0.5:
					mag = -mag
				out[cp:] += mag
			else:
				factor = rng.uniform(0.5, 2.0)
				out[cp:] *= factor
		return out


# ============================================================
# 17. GENERATOR
# ============================================================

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


class _StructuralGenerationReject(RuntimeError):
	"""Internal retry signal for semantic failures before observation noise."""
	def __init__(self, reason: str):
		super().__init__(reason)
		self.reason = str(reason)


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


def _worker_generate_chunk(args):
	"""Worker entry point for multiprocessing.Pool.

	Generates a contiguous chunk of series in a subprocess. Top-level so it
	is picklable on every start method (fork / spawn / forkserver).

	Parameters (packed in a tuple for `Pool.imap_unordered`)
	-------------------------------------------------------
	config           : GeneratorConfig                 — picklable dataclass
	start, end       : int                              — global row indices
	seed_material    : tuple[int, ...]                 — call-level stable entropy
	return_metadata  : bool
	strict           : bool
	dtype            : numpy dtype for the returned chunk

	Returns
	-------
	(start, chunk_array, metadata_list, local_stats)
	  chunk_array.shape == (end - start, T)
	"""
	config, start, end, seed_material, return_metadata, strict, dtype = args
	seed_material = tuple(int(x) for x in seed_material)

	# Rebuild generator from config (modules are stateless; cheap)
	gen = SyntheticTimeSeriesGenerator(config)
	T = gen.T
	n = end - start

	chunk = np.empty((n, T), dtype=dtype)
	metas: List[dict] = [] if return_metadata else None
	local_stats = {
		"n_attempts": 0,
		"n_rejected": 0,
		"n_dropped": 0,
		"retries_per_row": [],
		"rejection_reasons": {},
		"valid_rows": [],   # local indices that were successfully filled
		"realized": _empty_realized_summary(),
	}

	max_att = config.max_retries if (config.validation_enabled or config.pre_observation_validation_enabled) else 1
	for local_i in range(n):
		rng = _row_rng(seed_material, start + local_i)
		series = None
		meta: Optional[dict] = None
		attempts_used = 0
		for attempt in range(max_att):
			meta = {}
			local_stats["n_attempts"] += 1
			attempts_used = attempt + 1
			try:
				candidate = gen._generate_single(rng, meta)
			except _StructuralGenerationReject as exc:
				reason = exc.reason
				local_stats["n_rejected"] += 1
				local_stats["rejection_reasons"][reason] = local_stats["rejection_reasons"].get(reason, 0) + 1
				continue
			ok, reason = gen._validate_with_reason(candidate)
			if ok:
				series = candidate
				break
			local_stats["n_rejected"] += 1
			local_stats["rejection_reasons"][reason] = \
				local_stats["rejection_reasons"].get(reason, 0) + 1
		local_stats["retries_per_row"].append(attempts_used)

		if series is None:
			local_stats["n_dropped"] += 1
			if strict:
				raise RuntimeError(
					f"Failed to generate a valid series after {max_att} "
					f"retries (global series index {start + local_i}). "
					f"Rejection reasons so far: {local_stats['rejection_reasons']}"
				)
			continue  # leaves row as garbage; main process skips it via valid_rows

		chunk[local_i] = series  # implicit cast to dtype
		local_stats["valid_rows"].append(local_i)
		_accumulate_realized(local_stats["realized"], meta)
		if return_metadata and metas is not None:
			metas.append(meta if meta is not None else {})

	return start, chunk, metas, local_stats


# A production stage contains many generator components.  The online producer
# initializes one shared process pool with every component config and submits
# only compact ``(component_index, start, end)`` work items.  Keeping this
# context in each worker avoids serializing a large GeneratorConfig with every
# chunk and, more importantly, avoids creating one process pool per component.
_COMPONENT_WORKER_CONFIGS = None
_COMPONENT_WORKER_SEED_MATERIALS = None
_COMPONENT_WORKER_DTYPE = None


def _initialize_component_worker(configs, seed_materials, dtype) -> None:
	"""Initialize one global-pool worker with immutable component state."""
	global _COMPONENT_WORKER_CONFIGS
	global _COMPONENT_WORKER_SEED_MATERIALS
	global _COMPONENT_WORKER_DTYPE
	_COMPONENT_WORKER_CONFIGS = tuple(configs)
	_COMPONENT_WORKER_SEED_MATERIALS = tuple(
		tuple(int(value) for value in material) for material in seed_materials
	)
	_COMPONENT_WORKER_DTYPE = np.dtype(dtype)


def _worker_generate_component_chunk(args):
	"""Generate one tagged component chunk from shared worker state."""
	component_index, start, end = (int(value) for value in args)
	if (
		_COMPONENT_WORKER_CONFIGS is None
		or _COMPONENT_WORKER_SEED_MATERIALS is None
		or _COMPONENT_WORKER_DTYPE is None
	):
		raise RuntimeError("Global component worker was not initialized")
	if component_index < 0 or component_index >= len(_COMPONENT_WORKER_CONFIGS):
		raise IndexError(f"Invalid component index {component_index}")
	result = _worker_generate_chunk((
		_COMPONENT_WORKER_CONFIGS[component_index],
		start,
		end,
		_COMPONENT_WORKER_SEED_MATERIALS[component_index],
		False,
		True,
		_COMPONENT_WORKER_DTYPE,
	))
	return (component_index, *result)


class CanonicalProcessModule:
	"""Small, auditable process laws with geometry expressed relative to C."""

	@staticmethod
	def _period(config: GeneratorConfig, rng: np.random.Generator) -> Tuple[int, str, float]:
		band = str(_weighted_choice(config.canonical_visible_cycle_band_weights, rng))
		lo, hi = config.canonical_visible_cycle_ranges[band]
		cycles = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		return max(3, int(round(config.C / cycles))), band, cycles

	@staticmethod
	def _pulse(signal: np.ndarray, center: int, width: int, height: float,
			shape: str) -> None:
		if shape == "needle" or width == 1:
			if 0 <= center < len(signal):
				signal[center] += height
			return
		start = center - width // 2
		for j in range(width):
			idx = start + j
			if 0 <= idx < len(signal):
				if shape == "triangle":
					value = max(0.2, 1.0 - abs(j - width // 2) / max(width / 2, 1))
				elif shape == "shoulder":
					value = 1.0 if j == width // 2 else 0.25
				else:
					value = 1.0
				signal[idx] += height * value

	def __call__(self, T: int, config: GeneratorConfig, rng: np.random.Generator,
			metadata: Optional[dict] = None) -> np.ndarray:
		kind = config.canonical_process_type
		C = config.C
		if kind == "periodic_pulse":
			period, band, cycles = self._period(config, rng)
			width_frac = float(rng.uniform(*config.canonical_pulse_width_fraction_range))
			width = max(1, int(round(width_frac * period)))
			height = float(np.exp(rng.uniform(np.log(1.0), np.log(20.0))))
			phase = int(rng.integers(0, period))
			shape = str(rng.choice(["needle", "triangle", "plateau", "shoulder"],
				p=[0.45, 0.25, 0.15, 0.15]))
			signal = np.full(T, float(rng.uniform(0.0, 1.0)))
			for center in range(phase, T, period):
				if rng.random() < 0.05:
					continue
				jitter = int(rng.integers(-1, 2)) if rng.random() < 0.15 else 0
				cycle_height = height * (float(rng.uniform(0.75, 1.25)) if rng.random() < 0.20 else 1.0)
				self._pulse(signal, center + jitter, width, cycle_height, shape)
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, period=period,
					period_band=band, visible_cycles=cycles, width=width, shape=shape)
			return signal

		lo, hi = config.canonical_events_per_context_range
		events_per_context = int(rng.integers(int(lo), int(hi) + 1))
		n_events = max(1, int(rng.poisson(events_per_context * T / C)))
		if kind == "cumulative_counter":
			jumps = np.zeros(T)
			positions = rng.integers(0, T, size=n_events)
			np.add.at(jumps, positions, rng.choice([1.0, 2.0, 3.0, 5.0], size=n_events,
				p=[0.65, 0.22, 0.10, 0.03]))
			signal = np.cumsum(jumps)
			reset = bool(rng.random() < 0.35)
			if reset:
				period, band, cycles = self._period(config, rng)
				phase = int(rng.integers(0, period))
				boundaries = [0] + list(range(phase, T, period)) + [T]
				for start, end in zip(boundaries[:-1], boundaries[1:]):
					signal[start:end] = np.cumsum(jumps[start:end])
			else:
				period = band = cycles = None
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, events_per_context=events_per_context,
					reset=reset, period=period, period_band=band, visible_cycles=cycles)
			return signal

		if kind == "bounded_stock":
			capacity = float(rng.uniform(4.0, 20.0))
			state = float(rng.uniform(0.0, capacity))
			signal = np.empty(T)
			positions = sorted(int(v) for v in rng.integers(0, T, size=n_events))
			start = 0
			for pos in positions + [T]:
				signal[start:pos] = state
				if pos < T:
					change = float(rng.uniform(0.15, 0.65) * capacity)
					state = float(np.clip(state + (change if rng.random() < 0.52 else -change), 0.0, capacity))
				start = pos
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, events_per_context=events_per_context,
					capacity=capacity)
			return signal

		if kind == "threshold_hysteresis":
			period, band, cycles = self._period(config, rng)
			t = np.arange(T, dtype=float)
			phase = rng.uniform(0, 2 * np.pi)
			driver = np.sin(2 * np.pi * t / period + phase)
			driver += 0.2 * _causal_bounded_state(T, rng, max(0.005, 8.0 / C))
			state = int(driver[0] > 0)
			signal = np.empty(T)
			for i, value in enumerate(driver):
				if state == 0 and value >= 0.35:
					state = 1
				elif state == 1 and value <= -0.35:
					state = 0
				signal[i] = 2.0 * state + 0.08 * value
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, period=period,
					period_band=band, visible_cycles=cycles)
			return signal

		if kind == "refractory_renewal":
			minimum_gap = max(2, int(round(C * rng.uniform(1 / 64, 1 / 16))))
			mean_extra_gap = max(2, int(round(C * rng.uniform(1 / 32, 1 / 8))))
			signal = np.zeros(T)
			center = int(rng.integers(0, minimum_gap + mean_extra_gap))
			event_count = 0
			while center < T:
				height = float(np.exp(rng.uniform(np.log(0.5), np.log(8.0))))
				width = int(rng.integers(1, 5))
				self._pulse(signal, center, width, height, "shoulder")
				center += minimum_gap + int(rng.exponential(mean_extra_gap))
				event_count += 1
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, minimum_gap=minimum_gap,
					mean_extra_gap=mean_extra_gap, event_count=event_count)
			return signal

		raise ValueError(f"Unknown canonical process type: {kind}")


class SyntheticTimeSeriesGenerator:
	"""
    Orchestrates all pipeline stages to produce an (N_series, T) array.
    Each series also returns a metadata dict with ground-truth labels.
    """

	def __init__(self, config: GeneratorConfig):
		self.config = config
		self.T = config.total_length

		self._seasonality = SeasonalityModule()
		self._latent_calendar = LatentCalendarLayer()
		self._fm = FMModule()
		self._am = AMModule()
		self._lagged_driver = LaggedDriverModule()
		self._trend = TrendModule()
		self._impulse = ImpulseResponseModule()
		self._changepoint = ChangepointModule()
		self._ar_residual = ARResidualModule()
		self._lrd = LongRangeDependenceModule()
		self._intermittency = IntermittencyModule()
		self._scale_offset = ScaleOffsetModule()
		self._observation = ObservationModule()

	def generate(
			self, N_series: int, seed: int = None, return_metadata: bool = False,
			*, strict: bool = True, return_rejection_stats: bool = False,
			n_workers: Optional[int] = None,
			dtype=np.float32,
			show_progress: bool = True,
			desc: Optional[str] = None,
			chunk_size: Optional[int] = None,
	):
		"""Generate N_series synthetic time series.

        Parameters
        ----------
        N_series : int
            Number of series to generate.
        seed : int, optional
            Master seed. Each global row derives its own deterministic RNG from
            ``(seed, row_index)``, so results are invariant to worker count, chunk
            size, task scheduling, and serial versus parallel execution.
        return_metadata : bool
            If True, also return a list of per-series metadata dicts.
        strict : bool
            If True (default), raise RuntimeError when a valid series cannot
            be produced after ``max_retries`` attempts. If False, skip invalid
            series silently and return fewer rows.
        return_rejection_stats : bool
            If True, append a dict with per-reason rejection counts to the
            return tuple.
        n_workers : int, optional
            Number of worker processes for parallel generation.
              * None (default) → os.cpu_count() (use all cores)
              * 1              → serial execution with the same per-row RNGs as
                                 the parallel path
              * >1             → parallel via multiprocessing.Pool
            For N_series < 256, this auto-degrades to serial regardless.
        dtype : numpy dtype
            Output array dtype. Default ``np.float32`` halves memory vs float64
            and is generally what foundation-model training pipelines consume.
            The internal pipeline still computes in float64 for numerical
            stability; the cast happens only on the final write into the
            preallocated buffer. Pass ``np.float64`` to preserve full precision.
        show_progress : bool
            Show a tqdm progress bar for this generation call.
        desc : str, optional
            Description label for the progress bar (e.g. "Stage 03/50").
        chunk_size : int, optional
            Number of series per work unit handed to a worker. None → auto-pick
            ~64 chunks per worker for good load balance with low IPC overhead.
        """
		T = self.T
		seed_material = _master_seed_material(seed)

		# ── Decide execution mode ──
		if n_workers is None:
			n_workers = max(1, (os.cpu_count() or 1))
		# Below this threshold, parallelism is pure overhead.
		if N_series < 256 or n_workers <= 1:
			return self._generate_serial(
				N_series, seed_material, return_metadata, strict, return_rejection_stats,
				dtype, show_progress, desc,
			)

		# ── Parallel path ──
		# Auto chunk_size: aim for ~64 chunks per worker. Bounded so we never
		# ship absurdly large or tiny chunks across the pipe.
		if chunk_size is None:
			chunk_size = max(32, min(4096, N_series // (n_workers * 64) or 1))
		n_chunks = (N_series + chunk_size - 1) // chunk_size

		# Preallocate output buffer (this is the big memory win vs. vstack)
		dataset = np.empty((N_series, T), dtype=dtype)
		all_metadata: Optional[List[Optional[dict]]] = (
			[None] * N_series if return_metadata else None
		)

		stats = {
			"n_attempts": 0,
			"n_rejected": 0,
			"n_dropped": 0,
			"retries_per_row": [0] * N_series,
			"realized": _empty_realized_summary(),
			"rejection_reasons": {},
		}
		# Track which rows are actually valid (for non-strict mode where some
		# rows may be skipped and need to be compacted out at the end).
		valid_mask = np.zeros(N_series, dtype=bool)

		# Every task receives the same call-level entropy; each worker derives the
		# RNG from the global row index, so chunk boundaries cannot change rows.
		tasks = []
		for c in range(n_chunks):
			start = c * chunk_size
			end = min(start + chunk_size, N_series)
			tasks.append((
				self.config, start, end, seed_material,
				return_metadata, strict, dtype,
			))

		bar = _tqdm(
			total=N_series,
			desc=desc or f"Generating {N_series:,} series",
			disable=not show_progress,
			unit="series",
			smoothing=0.05,
		)
		try:
			ctx, mp_method = _select_mp_context()
			maxtasks = _mp_maxtasksperchild(default=16)
			result_timeout = _mp_result_timeout()

			# Do not launch more processes than there are work units. This matters
			# for small late-stage splits and reduces forkserver/spawn pressure.
			effective_workers = max(1, min(int(n_workers), int(n_chunks)))

			with ctx.Pool(
					processes=effective_workers,
					maxtasksperchild=maxtasks,
			) as pool:
				result_iter = pool.imap_unordered(
					_worker_generate_chunk, tasks, chunksize=1,
				)
				completed_chunks = 0
				while completed_chunks < n_chunks:
					try:
						if result_timeout is None:
							start, chunk, metas, local_stats = next(result_iter)
						else:
							start, chunk, metas, local_stats = result_iter.next(
								timeout=result_timeout
							)
					except _mp.TimeoutError as exc:
						pool.terminate()
						raise TimeoutError(
							f"No multiprocessing chunk finished within "
							f"{result_timeout:.1f}s. This usually means workers "
							f"are stuck, oversubscribed, or being OOM-killed. "
							f"mp_method={mp_method!r}, workers={effective_workers}, "
							f"chunk_size={chunk_size}, n_chunks={n_chunks}. "
							f"Try SYNTH_MP_START_METHOD=spawn and/or lower n_workers."
						) from exc

					completed_chunks += 1
					end = start + chunk.shape[0]
					dataset[start:end] = chunk
					# Aggregate stats
					stats["n_attempts"] += local_stats["n_attempts"]
					stats["n_rejected"] += local_stats["n_rejected"]
					stats["n_dropped"] += local_stats["n_dropped"]
					for k, v in local_stats["rejection_reasons"].items():
						stats["rejection_reasons"][k] = \
							stats["rejection_reasons"].get(k, 0) + v
					_merge_realized(stats["realized"], local_stats["realized"])
					# Per-row retry counts (chunked → splice into global)
					rpr = local_stats["retries_per_row"]
					stats["retries_per_row"][start:start + len(rpr)] = rpr
					# Mark valid rows
					for local_i in local_stats["valid_rows"]:
						valid_mask[start + local_i] = True
					# Metadata splice
					if return_metadata and metas is not None and all_metadata is not None:
						for j, local_i in enumerate(local_stats["valid_rows"]):
							all_metadata[start + local_i] = metas[j]
					bar.update(end - start)
		finally:
			bar.close()

		# Compact out dropped rows (non-strict mode)
		if stats["n_dropped"] > 0:
			dataset = dataset[valid_mask]
			if all_metadata is not None:
				all_metadata = [m for m, v in zip(all_metadata, valid_mask) if v]

		outputs = [dataset]
		if return_metadata:
			outputs.append(all_metadata)
		if return_rejection_stats:
			outputs.append(stats)
		if len(outputs) == 1:
			return outputs[0]
		return tuple(outputs)

	def _generate_serial(
			self, N_series, seed_material, return_metadata, strict, return_rejection_stats,
			dtype, show_progress, desc,
	):
		"""Original single-RNG serial path with preallocated output + progress bar.

		Uses the same deterministic per-row RNG construction as parallel workers.
		"""
		T = self.T
		seed_material = tuple(int(x) for x in seed_material)
		dataset = np.empty((N_series, T), dtype=dtype)
		all_metadata: Optional[List[Optional[dict]]] = (
			[None] * N_series if return_metadata else None
		)
		valid_mask = np.zeros(N_series, dtype=bool)

		stats = {
			"n_attempts": 0,
			"n_rejected": 0,
			"n_dropped": 0,
			"realized": _empty_realized_summary(),
			"retries_per_row": [],
			"rejection_reasons": {},
		}

		max_att = self.config.max_retries if (self.config.validation_enabled or self.config.pre_observation_validation_enabled) else 1
		bar = _tqdm(
			total=N_series,
			desc=desc or f"Generating {N_series:,} series",
			disable=not show_progress,
			unit="series",
			smoothing=0.05,
		)
		try:
			for i in range(N_series):
				rng = _row_rng(seed_material, i)
				series = None
				meta: Optional[dict] = None
				attempts_used = 0
				for attempt in range(max_att):
					meta = {}
					stats["n_attempts"] += 1
					attempts_used = attempt + 1
					try:
						candidate = self._generate_single(rng, meta)
					except _StructuralGenerationReject as exc:
						reason = exc.reason
						stats["n_rejected"] += 1
						stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1
						continue
					ok, reason = self._validate_with_reason(candidate)
					if ok:
						series = candidate
						break
					stats["n_rejected"] += 1
					stats["rejection_reasons"][reason] = \
						stats["rejection_reasons"].get(reason, 0) + 1
				stats["retries_per_row"].append(attempts_used)

				if series is None:
					stats["n_dropped"] += 1
					if strict:
						raise RuntimeError(
							f"Failed to generate a valid series after "
							f"{max_att} retries (series index {i}). "
							f"Rejection reasons so far: {stats['rejection_reasons']}"
						)
					bar.update(1)
					continue  # skip this series — row stays as garbage, masked out
				_accumulate_realized(stats["realized"], meta)
				dataset[i] = series  # implicit dtype cast
				valid_mask[i] = True
				if return_metadata and all_metadata is not None:
					all_metadata[i] = meta if meta is not None else {}
				bar.update(1)
		finally:
			bar.close()

		# Compact dropped rows
		if stats["n_dropped"] > 0:
			dataset = dataset[valid_mask]
			if all_metadata is not None:
				all_metadata = [m for m, v in zip(all_metadata, valid_mask) if v]

		outputs = [dataset]
		if return_metadata:
			outputs.append(all_metadata)
		if return_rejection_stats:
			outputs.append(stats)
		if len(outputs) == 1:
			return outputs[0]
		return tuple(outputs)

	# ------------------------------------------------------------------
	# Public API wrappers (avoid private-method coupling)
	# ------------------------------------------------------------------
	def generate_single(
			self, rng: np.random.Generator, metadata: Optional[dict] = None,
	) -> np.ndarray:
		"""Public wrapper around the single-series generation pipeline."""
		return self._generate_single(rng, metadata)

	def validate(self, series: np.ndarray) -> bool:
		"""Public wrapper around single-series validation."""
		return self._validate(series)

	def _validate_pre_observation_structure(
			self, signal: np.ndarray, metadata: Optional[dict] = None,
	) -> Tuple[bool, str]:
		"""Validate latent/structural content before scale and observation noise."""
		x = np.asarray(_calibration_view(signal, self.config), dtype=float)
		finite = x[np.isfinite(x)]
		if finite.size != x.size or finite.size == 0:
			return False, "preobs_nonfinite"
		mean = float(np.mean(finite))
		std = float(np.std(finite))
		rms = float(np.sqrt(np.mean(np.square(finite))))
		atol = max(0.0, float(self.config.preobs_near_constant_atol))
		rtol = max(0.0, float(self.config.preobs_near_constant_rtol))
		threshold = atol + rtol * (abs(mean) + 1.0)
		if metadata is not None:
			metadata["pre_observation_structure"] = {
				"mean": mean, "std": std, "rms": rms, "near_constant_threshold": threshold,
			}
		if std <= threshold:
			return False, "preobs_near_constant"
		return True, "ok"

	def _generate_single(
			self, rng: np.random.Generator, metadata: Optional[dict] = None,
	) -> np.ndarray:
		cfg = self.config
		T = self.T
		if metadata is not None:
			metadata["probabilistic_law"] = str(cfg.probabilistic_law)
			metadata["probabilistic_subtype"] = str(cfg.probabilistic_subtype)

		def _maybe_fm(sig, scope_tag):
			"""Apply FM if fm_enabled and the current scope matches cfg.fm_scope."""
			if not cfg.fm_enabled:
				return sig
			# Legacy behavior: only warp when seasonality is also on.
			if cfg.fm_scope == "seasonality_only":
				return self._fm(sig, T, cfg, rng) if (
						scope_tag == "post_seasonality" and cfg.seasonality_enabled
				) else sig
			if cfg.fm_scope == "pre_trend" and scope_tag == "pre_trend":
				return self._fm(sig, T, cfg, rng)
			if cfg.fm_scope == "pre_changepoint" and scope_tag == "pre_changepoint":
				return self._fm(sig, T, cfg, rng)
			if cfg.fm_scope == "always" and scope_tag == "post_seasonality":
				return self._fm(sig, T, cfg, rng)
			return sig

		# ── Stage 1: Seasonality ──
		if cfg.canonical_process_type != "none":
			signal = CanonicalProcessModule()(T, cfg, rng, metadata)
			seas_meta = {}
		elif cfg.seasonality_enabled:
			signal, seas_meta = self._seasonality(T, cfg.C, cfg, rng)
			if metadata is not None:
				metadata["seasonality"] = seas_meta
		else:
			signal = np.zeros(T)
			seas_meta = {}

		dominant_period = seas_meta.get("dominant_full", None)
		if dominant_period is None:
			dominant_period = seas_meta.get("dominant_partial", None)

		# ── Stage 2a: FM Warp (legacy slot: after seasonality, before latent calendar) ──
		signal = _maybe_fm(signal, "post_seasonality")

		# ── Stage 3: LatentCalendarLayer ──
		if cfg.latent_calendar_enabled:
			# Pass only context-visible seasonal periods so the phase-grammar
			# layer can optionally create nested latent cycles through neutral
			# ratio coupling without anchoring to a partial cycle that the
			# univariate model could not infer from context alone.
			periods = seas_meta.get("periods_used", []) or []
			vis_classes = seas_meta.get("visibility_classes", []) or []
			seasonal_periods = [
				float(p) for p, vc in zip(periods, vis_classes)
				if vc == "full"
			]
			signal, pfm_meta = self._latent_calendar(
				signal, T, cfg, rng, C=cfg.C, seasonal_periods=seasonal_periods,
			)
			if metadata is not None:
				metadata["latent_calendar"] = pfm_meta

		# ── Stage 3b: explicit lagged latent driver ──
		if cfg.lagged_driver_enabled:
			signal = self._lagged_driver(signal, T, cfg, rng, metadata)

		# ── Stage 4: AM Envelope ──
		if cfg.am_enabled:
			envelope = self._am(T, cfg, rng)
			signal = signal * envelope

		# ── Stage 2b: FM Warp (pre_trend slot — applies when fm_scope="pre_trend") ──
		signal = _maybe_fm(signal, "pre_trend")

		# ── Stage 5: Trend ──
		if cfg.trend_enabled:
			signal = signal + self._trend(T, cfg, rng, metadata)

		# ── Stage 6: Impulse Response ──
		if cfg.impulse_enabled:
			signal = self._impulse(signal, T, cfg, rng, metadata)

		# ── Stage 2c: FM Warp (pre_changepoint slot) ──
		signal = _maybe_fm(signal, "pre_changepoint")

		# ── Stage 7: Changepoint / Regime ──
		noise_var_mult = None
		if cfg.changepoint_enabled:
			signal, noise_var_mult = self._changepoint(signal, T, cfg, rng, metadata)

		# ── Stage 8: AR/GARCH Residuals ──
		if cfg.ar_residual_enabled:
			signal_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
			ar_resid = self._ar_residual(T, signal_std, cfg, rng, metadata, dominant_period)
			signal = signal + ar_resid

		# ── Stage 9: Long-Range Dependence ──
		lrd_vol_mult = None
		if cfg.long_range_enabled:
			signal_std = np.nanstd(_calibration_view(signal, cfg)) + 1e-12
			lrd_level, lrd_vol = self._lrd(T, signal_std, cfg, rng, metadata)
			signal = signal + lrd_level
			lrd_vol_mult = lrd_vol

		# ── Stage 10: Intermittency ──
		props = SignalProperties()

		if cfg.intermittency_enabled:
			signal = self._intermittency(signal, T, cfg, rng, metadata)

			int_mode = metadata.get("intermittency_mode", "none") if metadata \
				else cfg.intermittency_mode
			if int_mode in ("discrete_counts", "zip", "zinb"):
				props.non_negative = True
				props.integer_valued = True
				props.sparse = (int_mode in ("zip", "zinb"))
			elif int_mode == "croston":
				props.non_negative = True
				props.sparse = True
			elif int_mode in ("hawkes_continuous", "self_correcting"):
				props.non_negative = True
				props.sparse = True
			elif int_mode == "sparse_continuous":
				props.sparse = True

		if cfg.pre_observation_validation_enabled:
			ok_pre, reason_pre = self._validate_pre_observation_structure(signal, metadata)
			if not ok_pre:
				raise _StructuralGenerationReject(reason_pre)

		if metadata is not None:
			metadata["signal_std_pre_obs"] = float(np.nanstd(signal))

		# ── Stage 11: Scale / Offset (semantic-safe — respects props) ──
		if cfg.scale_offset_enabled:
			signal = self._scale_offset(signal, cfg, rng, metadata, props=props)
			# No post-hoc property-clearing needed: ScaleOffsetModule now
			# restricts the affine transform so that integer_valued and
			# non_negative are preserved by construction for those branches.

		# ── HDR detection ──
		# Flag rows with extreme dynamic range so the observation layer
		# uses log quantization and skips hard percentile clipping.
		if cfg.hdr_detection_enabled:
			finite = _finite_calibration_view(signal, cfg)
			if len(finite) > 0:
				max_abs = float(np.max(np.abs(finite)))
				sig_std = float(np.std(finite)) + 1e-12
				if sig_std > 0 and (max_abs / sig_std) > cfg.hdr_ratio_threshold:
					props.high_dynamic_range = True
				# Also flag signals whose raw magnitude spans many decades
				nonzero_abs = np.abs(finite[finite != 0])
				if len(nonzero_abs) > 10:
					dyn_range = nonzero_abs.max() / (nonzero_abs.min() + 1e-30)
					if dyn_range > cfg.hdr_ratio_threshold:
						props.high_dynamic_range = True

		if metadata is not None:
			metadata["props_final"] = {
				"non_negative": bool(props.non_negative),
				"integer_valued": bool(props.integer_valued),
				"bounded": bool(props.bounded),
				"sparse": bool(props.sparse),
				"high_dynamic_range": bool(props.high_dynamic_range),
			}

		# ── Stage 12: Observation Layer ──
		structural_zero_mask = None
		zero_policy = str(getattr(cfg, "obs_structural_zero_policy", "measured"))
		if bool(getattr(cfg, "obs_preserve_structural_zeros", False)):
			zero_policy = "exact"
		structural_zero_intended = bool(
			cfg.latent_calendar_enabled and (
				float(getattr(cfg, "schedule_zero_symbol_prob", 0.0)) > 0.0
				or getattr(cfg, "schedule_slot_active_frac_range", None) is not None
			)
		)
		if structural_zero_intended:
			pre_observation_zero_mask = np.asarray(signal == 0.0, dtype=bool)
			if metadata is not None:
				metadata["structural_zero_pre_obs_count"] = int(pre_observation_zero_mask.sum())
				metadata["structural_zero_policy"] = zero_policy
				metadata["structural_zero_pre_obs_fraction"] = float(pre_observation_zero_mask.mean())
			if zero_policy in {"exact", "censored"}:
				structural_zero_mask = pre_observation_zero_mask

		if cfg.observation_enabled:
			signal = self._observation(
				signal, T, cfg, rng, noise_var_mult, lrd_vol_mult, metadata,
				props=props,
			)
			if structural_zero_mask is not None and np.any(structural_zero_mask):
				signal = np.asarray(signal).copy()
				if zero_policy == "exact":
					signal[structural_zero_mask] = 0.0
				else:
					signal[structural_zero_mask] = np.maximum(signal[structural_zero_mask], 0.0)
				if metadata is not None:
					metadata["structural_zeros_reimposed_post_obs"] = int(structural_zero_mask.sum())

		if metadata is not None:
			finite_mask = np.isfinite(signal)
			if finite_mask.any():
				valid = signal[finite_mask]
				metadata["signal_range_post_obs"] = (float(valid.min()), float(valid.max()))
			else:
				metadata["signal_range_post_obs"] = (float("nan"), float("nan"))
			metadata["nan_fraction"] = float(np.isnan(signal).mean())

		return signal

	def _validate(self, series: np.ndarray) -> bool:
		"""Backward-compatible validation wrapper."""
		return self._validate_with_reason(series)[0]

	def _validate_with_reason(self, series: np.ndarray) -> Tuple[bool, str]:
		"""Validation that returns a reason string for bookkeeping."""
		if not self.config.validation_enabled:
			return True, "disabled"

		finite = series[np.isfinite(series)]

		nan_frac = 1.0 - len(finite) / len(series)
		if nan_frac > self.config.val_nan_fraction_max:
			return False, "nan_fraction"

		if len(finite) == 0:
			return False, "all_nonfinite"

		if np.any(np.isinf(series)):
			return False, "inf"

		context_finite = _finite_calibration_view(series, self.config)
		if self.config.val_near_constant_enabled and len(context_finite) > 1:
			std = float(np.std(context_finite))
			mean_abs = abs(float(np.mean(context_finite)))
			threshold = max(0.0, float(self.config.val_near_constant_atol)) + \
				max(0.0, float(self.config.val_near_constant_rtol)) * (mean_abs + 1.0)
			if std <= threshold:
				return False, "context_near_constant"

		abs_finite = np.abs(finite)
		max_abs = float(np.max(abs_finite))
		if max_abs > self.config.val_max_abs:
			return False, "max_abs"

		std = float(np.std(finite))
		if std > self.config.val_std_max:
			return False, "std_max"

		if std > 1e-12 and max_abs / std > self.config.val_max_to_std_ratio_max:
			return False, "max_to_std_ratio"

		return True, "ok"
