"""Waveform kernels for seasonal spikes and recurring calendar events."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

def _render_waveform(waveform: str, phi: np.ndarray) -> np.ndarray:
	"""
    Render a single named waveform for phase array phi ∈ [0, 1).

    Returned values are in [-1, 1] (or [0, 1] for one-sided shapes).
    The caller scales by amplitude.
    """
	if waveform == "box":
		return np.where(phi < 0.5, 1.0, -1.0).astype(float)

	elif waveform == "triangle":
		return (1.0 - 4.0 * np.abs(phi - 0.5)).clip(-1, 1)

	elif waveform == "half_sine":
		return np.sin(np.pi * phi)

	elif waveform == "gaussian":
		# std ≈ 0.15 of cycle width so it fits inside the window
		return np.exp(-0.5 * ((phi - 0.5) / 0.15) ** 2)

	elif waveform == "exp_decay":
		# Fast rise at phi=0, exponential decay
		return np.exp(-5.0 * phi)

	elif waveform == "double_exp":
		# Symmetric: rises then decays (like a bump)
		return np.exp(-8.0 * np.abs(phi - 0.5))

	elif waveform == "saw":
		return 1.0 - 2.0 * phi  # linear ramp from +1 to -1

	else:
		raise ValueError(f"Unknown waveform '{waveform}'. "
						 "Choose: box | triangle | half_sine | gaussian | "
						 "exp_decay | double_exp | saw")


# ── Shared kernel renderer + amplitude sampler ──
#
# Single source of truth for narrow recurring kernels. Used by:
#   - PeriodicLayer._sample_spike_overlay   (seasonal spikes)
#   - _sample_event_mix / _render_event     (phase-local events)
#
# A "kernel" here is a length-K_int 1-D array, zero outside the support
# window, peaking at a configurable amplitude. The shape is one of the
# named waveforms above (rendered over a centred local phase). Bridge-
# safety (kernel ends at zero) is guaranteed for finite-support shapes
# (gaussian uses the analytic form which decays smoothly to ≈0).


def _sample_kernel_amplitude(
		rng: np.random.Generator,
		*,
		use_log: bool,
		log_range: Tuple[float, float],
		extreme_prob: float,
		extreme_range: Tuple[float, float],
		legacy_range: Optional[Tuple[float, float]] = None,
) -> float:
	"""Sample a non-negative amplitude (sign applied by caller).

    When use_log=True, samples log-uniform over [log_range], with probability
    extreme_prob from the heavy-tail [extreme_range]. When use_log=False,
    falls back to uniform over legacy_range (backward-compatible behaviour).

    Real-world recurring-event magnitudes are roughly log-distributed; a
    uniform sampler over [a, b] puts equal mass on the lower and upper
    octaves and underweights the middle. Log-uniform corrects this.
    """
	if not use_log:
		if legacy_range is None:
			raise ValueError("legacy_range required when use_log=False")
		return float(rng.uniform(*legacy_range))
	if extreme_prob > 0.0 and rng.random() < extreme_prob:
		lo, hi = extreme_range
	else:
		lo, hi = log_range
	lo = max(float(lo), 1e-6)
	hi = max(float(hi), lo * (1.0 + 1e-6))
	return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _apply_width_amp_coupling(
		width_frac: float, amplitude: float, coupling: float
) -> float:
	"""Weakly couple width to amplitude: large events tend to be wider.

    width *= 1 + coupling * log(|amp|+1). Coupling=0 disables. Default
    0.02 gives a ~6% width increase for a 20× amplitude event, ~10% for
    100× — enough to be realistic, small enough not to dominate width
    sampling.
    """
	if coupling <= 0.0:
		return width_frac
	factor = 1.0 + coupling * float(np.log1p(abs(amplitude)))
	return float(width_frac) * factor


def _render_kernel(
		waveform: str,
		K_int: int,
		amplitude: float,
) -> np.ndarray:
	"""Render a length-K_int kernel of the given waveform, peaking at
    amplitude. Output is 1-D; caller is responsible for placement.

    The kernel is rendered over local phase phi = i/(K_int-1) ∈ [0, 1] so
    the underlying _render_waveform gets the same parameterisation it does
    inside EventMixTemplate. For symmetric finite-support waveforms (
    triangle, half_sine, gaussian, double_exp), the kernel is centred at
    K_int//2 and tapers to ≈0 at the boundaries — bridge-safe when added
    to a cycle template that already has bridge=True.
    """
	if K_int < 2:
		return np.array([float(amplitude)])
	phi = np.linspace(0.0, 1.0, K_int, endpoint=True)
	base = _render_waveform(waveform, phi)
	# Normalise to peak magnitude 1 so amplitude semantics are consistent
	# across waveforms (a "5x amplitude spike" peaks at ±5 regardless of
	# whether it is gaussian or triangle).
	peak = float(np.max(np.abs(base)))
	if peak < 1e-12:
		return np.zeros(K_int)
	return amplitude * (base / peak)
