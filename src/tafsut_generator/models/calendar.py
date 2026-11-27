"""Latent calendars that mix recurring templates and apply them to a signal."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ..settings import GeneratorConfig, _CALENDAR_ARCHETYPES
from ._shared import (
    _StructuralGenerationReject, _inclusive_int, _sample_periodic_gate,
    _stable_sigmoid, _weighted_choice,
)
from ._waveforms import _apply_width_amp_coupling, _render_kernel, _sample_kernel_amplitude
from .atomic import _auto_K, _auto_L, generate_atomic_shape
from .calendar_templates import (
    CanonicalWaveTemplate, EventMixTemplate, EventTypeSpec, LatentCalendarBasis,
    MotifShapeSpec, MotifSlotTemplate, PiecewiseTemplate, SlotTemplate,
    _layout_typed_symbols, _render_template, _sample_n_types, _sample_typed_counts,
)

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
