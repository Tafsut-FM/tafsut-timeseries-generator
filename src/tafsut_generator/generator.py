"""Compose the white-box models into a synthetic time series."""

from __future__ import annotations

import multiprocessing as _mp
import os
from typing import Any, Dict, List, Optional, Tuple

from ._runtime import _tqdm
from ._sampling import (
    _accumulate_realized, _empty_realized_summary, _master_seed_material,
    _merge_realized, _mp_maxtasksperchild, _mp_result_timeout, _row_rng, _select_mp_context,
)
from .models._shared import (
    SignalProperties, _StructuralGenerationReject, _calibration_view, _finite_calibration_view,
)
from .models.calendar import LatentCalendarLayer
from .models.canonical import CanonicalProcessModule
from .models.events import ChangepointModule, ImpulseResponseModule
from .models.intermittency import IntermittencyModule
from .models.lagged import LaggedDriverModule
from .models.modulation import AMModule, FMModule
from .models.observation import ObservationModule, ScaleOffsetModule
from .models.residuals import ARResidualModule, LongRangeDependenceModule
from .models.seasonality import SeasonalityModule
from .models.trend import TrendModule
from .settings import GeneratorConfig

import numpy as np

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
