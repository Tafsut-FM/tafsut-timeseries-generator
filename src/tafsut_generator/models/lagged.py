"""Latent drivers and delayed responses within a series."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..settings import GeneratorConfig
from ._shared import _inclusive_int, _weighted_choice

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
