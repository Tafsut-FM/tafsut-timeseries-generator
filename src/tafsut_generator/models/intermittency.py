"""Intermittent activity, count processes, and sparse event dynamics."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..settings import GeneratorConfig, IntermittencyMode
from ._shared import (
    _calibration_standardize, _calibration_view, _causal_bounded_state,
    _inclusive_int, _sample_periodic_gate, _stable_sigmoid, _weighted_choice,
)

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
