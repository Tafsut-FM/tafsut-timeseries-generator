"""Transient impulse responses, changepoints, and regime shifts."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..settings import GeneratorConfig
from ._shared import _calibration_view, _inclusive_int, _weighted_choice
from .atomic import generate_atomic_shape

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
