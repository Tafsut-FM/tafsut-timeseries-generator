"""Settings and defaults for the built-in generator models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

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
