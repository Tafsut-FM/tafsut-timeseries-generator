"""Stochastic frequency warping and amplitude envelopes."""

from __future__ import annotations

import numpy as np

from ..settings import GeneratorConfig
from ._shared import _causal_bounded_state

class FMModule:
	def __call__(
			self, signal: np.ndarray, T: int, config: GeneratorConfig,
			rng: np.random.Generator,
	) -> np.ndarray:
		if config.fm_L_range is not None:
			lo, hi = config.fm_L_range
			L = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		else:
			L = float(config.fm_L)
		raw = _causal_bounded_state(T, rng, L)
		rate = np.maximum(1e-3, 1.0 + float(config.fm_depth) * raw)
		phase = np.zeros(T, dtype=float)
		if T > 1:
			phase[1:] = np.cumsum(rate[:-1])
		# A causal warp may delay the source clock but never read signal[t+1:].
		source_phase = np.minimum(phase, np.arange(T, dtype=float))
		return np.interp(source_phase, np.arange(T, dtype=float), signal)

class AMModule:
	def __call__(
			self, T: int, config: GeneratorConfig, rng: np.random.Generator
	) -> np.ndarray:
		if config.am_L_range is not None:
			lo, hi = config.am_L_range
			L = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		else:
			L = float(config.am_L)
		raw = _causal_bounded_state(T, rng, L)
		return config.am_min + (config.am_max - config.am_min) * (raw + 1.0) / 2.0
