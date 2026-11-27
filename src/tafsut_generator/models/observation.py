"""Support-preserving affine transforms and measurement effects."""

from __future__ import annotations

from copy import copy

import numpy as np
from scipy.signal import lfilter

from ..settings import GeneratorConfig, NoiseFamilyType
from ._shared import (
    SignalProperties, _calibration_view, _causal_bounded_state, _finite_calibration_view,
    _inclusive_int, _weighted_choice,
)

def _colored_ar1(rho: float, white: np.ndarray) -> np.ndarray:
	"""Coloured AR(1) noise via lfilter."""
	T = len(white)
	scale = np.sqrt(1.0 - rho * rho)
	inp = np.empty(T)
	inp[0] = white[0]
	inp[1:] = scale * white[1:]
	return lfilter(np.array([1.0]), np.array([1.0, -rho]), inp)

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
