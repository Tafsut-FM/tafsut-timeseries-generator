"""Multiscale periodic recurrence and its seasonal composition."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..settings import GeneratorConfig
from ._shared import _causal_bounded_state, _inclusive_int, _weighted_choice
from ._waveforms import _apply_width_amp_coupling, _render_kernel, _sample_kernel_amplitude
from .atomic import _auto_K, _auto_L, generate_atomic_shape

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
