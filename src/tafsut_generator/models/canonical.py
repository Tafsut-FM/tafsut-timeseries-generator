"""Direct generative laws for baseline time-series shapes and event patterns."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..settings import GeneratorConfig
from ._shared import _causal_bounded_state, _weighted_choice

class CanonicalProcessModule:
	"""Small, auditable process laws with geometry expressed relative to C."""

	@staticmethod
	def _period(config: GeneratorConfig, rng: np.random.Generator) -> Tuple[int, str, float]:
		band = str(_weighted_choice(config.canonical_visible_cycle_band_weights, rng))
		lo, hi = config.canonical_visible_cycle_ranges[band]
		cycles = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
		return max(3, int(round(config.C / cycles))), band, cycles

	@staticmethod
	def _pulse(signal: np.ndarray, center: int, width: int, height: float,
			shape: str) -> None:
		if shape == "needle" or width == 1:
			if 0 <= center < len(signal):
				signal[center] += height
			return
		start = center - width // 2
		for j in range(width):
			idx = start + j
			if 0 <= idx < len(signal):
				if shape == "triangle":
					value = max(0.2, 1.0 - abs(j - width // 2) / max(width / 2, 1))
				elif shape == "shoulder":
					value = 1.0 if j == width // 2 else 0.25
				else:
					value = 1.0
				signal[idx] += height * value

	def __call__(self, T: int, config: GeneratorConfig, rng: np.random.Generator,
			metadata: Optional[dict] = None) -> np.ndarray:
		kind = config.canonical_process_type
		C = config.C
		if kind == "periodic_pulse":
			period, band, cycles = self._period(config, rng)
			width_frac = float(rng.uniform(*config.canonical_pulse_width_fraction_range))
			width = max(1, int(round(width_frac * period)))
			height = float(np.exp(rng.uniform(np.log(1.0), np.log(20.0))))
			phase = int(rng.integers(0, period))
			shape = str(rng.choice(["needle", "triangle", "plateau", "shoulder"],
				p=[0.45, 0.25, 0.15, 0.15]))
			signal = np.full(T, float(rng.uniform(0.0, 1.0)))
			for center in range(phase, T, period):
				if rng.random() < 0.05:
					continue
				jitter = int(rng.integers(-1, 2)) if rng.random() < 0.15 else 0
				cycle_height = height * (float(rng.uniform(0.75, 1.25)) if rng.random() < 0.20 else 1.0)
				self._pulse(signal, center + jitter, width, cycle_height, shape)
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, period=period,
					period_band=band, visible_cycles=cycles, width=width, shape=shape)
			return signal

		lo, hi = config.canonical_events_per_context_range
		events_per_context = int(rng.integers(int(lo), int(hi) + 1))
		n_events = max(1, int(rng.poisson(events_per_context * T / C)))
		if kind == "cumulative_counter":
			jumps = np.zeros(T)
			positions = rng.integers(0, T, size=n_events)
			np.add.at(jumps, positions, rng.choice([1.0, 2.0, 3.0, 5.0], size=n_events,
				p=[0.65, 0.22, 0.10, 0.03]))
			signal = np.cumsum(jumps)
			reset = bool(rng.random() < 0.35)
			if reset:
				period, band, cycles = self._period(config, rng)
				phase = int(rng.integers(0, period))
				boundaries = [0] + list(range(phase, T, period)) + [T]
				for start, end in zip(boundaries[:-1], boundaries[1:]):
					signal[start:end] = np.cumsum(jumps[start:end])
			else:
				period = band = cycles = None
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, events_per_context=events_per_context,
					reset=reset, period=period, period_band=band, visible_cycles=cycles)
			return signal

		if kind == "bounded_stock":
			capacity = float(rng.uniform(4.0, 20.0))
			state = float(rng.uniform(0.0, capacity))
			signal = np.empty(T)
			positions = sorted(int(v) for v in rng.integers(0, T, size=n_events))
			start = 0
			for pos in positions + [T]:
				signal[start:pos] = state
				if pos < T:
					change = float(rng.uniform(0.15, 0.65) * capacity)
					state = float(np.clip(state + (change if rng.random() < 0.52 else -change), 0.0, capacity))
				start = pos
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, events_per_context=events_per_context,
					capacity=capacity)
			return signal

		if kind == "threshold_hysteresis":
			period, band, cycles = self._period(config, rng)
			t = np.arange(T, dtype=float)
			phase = rng.uniform(0, 2 * np.pi)
			driver = np.sin(2 * np.pi * t / period + phase)
			driver += 0.2 * _causal_bounded_state(T, rng, max(0.005, 8.0 / C))
			state = int(driver[0] > 0)
			signal = np.empty(T)
			for i, value in enumerate(driver):
				if state == 0 and value >= 0.35:
					state = 1
				elif state == 1 and value <= -0.35:
					state = 0
				signal[i] = 2.0 * state + 0.08 * value
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, period=period,
					period_band=band, visible_cycles=cycles)
			return signal

		if kind == "refractory_renewal":
			minimum_gap = max(2, int(round(C * rng.uniform(1 / 64, 1 / 16))))
			mean_extra_gap = max(2, int(round(C * rng.uniform(1 / 32, 1 / 8))))
			signal = np.zeros(T)
			center = int(rng.integers(0, minimum_gap + mean_extra_gap))
			event_count = 0
			while center < T:
				height = float(np.exp(rng.uniform(np.log(0.5), np.log(8.0))))
				width = int(rng.integers(1, 5))
				self._pulse(signal, center, width, height, "shoulder")
				center += minimum_gap + int(rng.exponential(mean_extra_gap))
				event_count += 1
			if metadata is not None:
				metadata["canonical_process"] = dict(type=kind, minimum_gap=minimum_gap,
					mean_extra_gap=mean_extra_gap, event_count=event_count)
			return signal

		raise ValueError(f"Unknown canonical process type: {kind}")
