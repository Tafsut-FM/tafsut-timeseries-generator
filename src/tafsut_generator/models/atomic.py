"""Bounded random shapes and interpolation shared across models."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ._shared import _weighted_choice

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
