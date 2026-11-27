"""Deterministic and stochastic trend models."""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.signal import lfilter

from ..settings import GeneratorConfig
from ._shared import _causal_bounded_state, _inclusive_int, _weighted_choice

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
