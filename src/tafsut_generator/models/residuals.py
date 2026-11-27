"""Autoregressive, volatility, and long-memory residual models."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.signal import lfilter

from .._runtime import _njit
from ..settings import GeneratorConfig
from ._shared import _calibration_standardize, _causal_bounded_state, _weighted_choice

@_njit(cache=True)
def _garch_loop(
		z: np.ndarray, omega: float, alpha: float, beta: float,
		gamma: float, unconditional_var: float, gjr: bool,
) -> np.ndarray:
	T = len(z)
	sigma2 = np.empty(T)
	eps = np.empty(T)
	sigma2[0] = unconditional_var
	eps[0] = z[0] * np.sqrt(unconditional_var)
	if gjr:
		for t in range(1, T):
			e_prev = eps[t - 1]
			e2 = e_prev * e_prev
			lev = gamma * e2 * (e_prev < 0)
			s2 = omega + alpha * e2 + beta * sigma2[t - 1] + lev
			if s2 < 1e-12:
				s2 = 1e-12
			sigma2[t] = s2
			eps[t] = z[t] * np.sqrt(s2)
	else:
		for t in range(1, T):
			e2 = eps[t - 1] * eps[t - 1]
			s2 = omega + alpha * e2 + beta * sigma2[t - 1]
			if s2 < 1e-12:
				s2 = 1e-12
			sigma2[t] = s2
			eps[t] = z[t] * np.sqrt(s2)
	return eps

def _arfima_coeffs(d: float, n_coeff: int) -> np.ndarray:
	"""ARFIMA(0,d,0) fractional-integration coefficients for (1-B)^(-d)."""
	pi_coeffs = np.empty(n_coeff)
	pi_coeffs[0] = 1.0
	if n_coeff <= 1:
		return pi_coeffs
	k = np.arange(1, n_coeff, dtype=float)
	# psi_k = psi_{k-1} * (k - 1 + d) / k. Positive d therefore
	# produces persistent positive low-lag dependence; negative d is antipersistent.
	ratios = (k - 1.0 + float(d)) / k
	np.cumprod(ratios, out=pi_coeffs[1:])
	return pi_coeffs


def _sar_vectorised(residuals: np.ndarray, P: int, coeff: float) -> np.ndarray:
	"""Seasonal AR addition without a Python loop."""
	sar = np.zeros_like(residuals)
	sar[P:] = coeff * residuals[:-P]
	return residuals + sar

class ARResidualModule:
	"""
    ARMA(p,q) residuals with optional SAR terms and GARCH/GJR-GARCH
    volatility dynamics. Uses scipy.signal.lfilter for the ARMA filter.
    """

	def __call__(
			self, T: int, signal_std: float, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
			dominant_period: int = None,
	) -> np.ndarray:
		p = rng.integers(config.ar_order_range[0], config.ar_order_range[1] + 1)
		q = rng.integers(config.ar_ma_order_range[0], config.ar_ma_order_range[1] + 1)

		ar_coeffs = self._sample_stationary_ar(p, rng)
		ma_coeffs = rng.uniform(-0.8, 0.8, size=q) if q > 0 else np.array([])

		base_std = max(signal_std, float(config.ar_innovation_std_floor)) * config.ar_variance_scale

		# Choose volatility model
		if config.ar_vol_model == "random":
			vol_model = _weighted_choice(config.ar_vol_model_weights, rng)
		else:
			vol_model = config.ar_vol_model

		# Generate innovations with volatility dynamics
		if vol_model == "garch" or vol_model == "gjr_garch":
			innovations = self._garch_innovations(T, base_std, config, rng, gjr=(vol_model == "gjr_garch"))
		elif vol_model == "atomic_shape":
			hetero_env = _causal_bounded_state(T, rng, 0.005)
			hetero_env = 0.3 + 1.7 * (hetero_env + 1.0) / 2.0
			innovations = rng.normal(0, 1, size=T) * base_std * hetero_env
		else:  # constant
			innovations = rng.normal(0, 1, size=T) * base_std

		# ARMA filter via lfilter
		# Transfer function: H(z) = (1 + θ₁z⁻¹ + ... + θ_q z⁻ᵠ) / (1 - φ₁z⁻¹ - ... - φ_p z⁻ᵖ)
		ma_poly = np.concatenate([[1.0], ma_coeffs]) if q > 0 else np.array([1.0])
		ar_poly = np.concatenate([[1.0], -ar_coeffs])
		residuals = lfilter(ma_poly, ar_poly, innovations)

		# Optional seasonal AR term
		if (config.ar_seasonal_enabled and dominant_period is not None
				and dominant_period > 1 and rng.random() < config.ar_seasonal_prob):
			P = int(dominant_period)
			sar_coeff = rng.uniform(*config.ar_seasonal_coeff_range)
			residuals = _sar_vectorised(residuals, P, sar_coeff)

		if metadata is not None:
			metadata["ar_order"] = int(p)
			metadata["ma_order"] = int(q)
			metadata["ar_vol_model"] = vol_model

		return residuals

	def _garch_innovations(
			self, T: int, base_std: float, config: GeneratorConfig,
			rng: np.random.Generator, gjr: bool = False,
	) -> np.ndarray:
		omega = rng.uniform(*config.garch_omega_range) * base_std ** 2
		alpha = rng.uniform(*config.garch_alpha_range)
		beta_max = min(config.garch_beta_range[1], 0.999 - alpha)
		beta_min = min(config.garch_beta_range[0], beta_max)
		beta = rng.uniform(beta_min, beta_max)

		gamma = 0.0
		if gjr:
			gamma_max = min(config.gjr_gamma_range[1], 2.0 * (0.999 - alpha - beta))
			gamma_min = min(config.gjr_gamma_range[0], gamma_max)
			gamma = rng.uniform(gamma_min, max(gamma_min, gamma_max))

		z = rng.normal(0, 1, size=T)
		unconditional_var = omega / max(1.0 - alpha - beta - 0.5 * gamma, 0.01)
		eps = _garch_loop(z, omega, alpha, beta, gamma, unconditional_var, gjr)
		return eps

	@staticmethod
	def _sample_stationary_ar(p: int, rng: np.random.Generator) -> np.ndarray:
		if p == 0:
			return np.array([])
		pacf = rng.uniform(-0.95, 0.95, size=p)
		ar = np.zeros(p)
		ar[0] = pacf[0]
		for k in range(1, p):
			ar_prev = ar[:k].copy()
			ar[k] = pacf[k]
			for j in range(k):
				ar[j] = ar_prev[j] - pacf[k] * ar_prev[k - 1 - j]
		return ar

class LongRangeDependenceModule:
	"""
    Fractional Gaussian Noise (fGn) or ARFIMA.
    Full Hurst range (0.05, 0.98) including anti-persistent.
    Can target level, volatility, or both.
    """

	def __call__(
			self, T: int, signal_std: float, config: GeneratorConfig,
			rng: np.random.Generator, metadata: dict = None,
	) -> Tuple[np.ndarray, Optional[np.ndarray]]:
		"""
        Returns
        -------
        level_component : np.ndarray of shape (T,) — additive to signal
        vol_component   : np.ndarray of shape (T,) or None — multiplicative to noise variance
        """
		H = rng.uniform(*config.lrd_hurst_range)

		# Choose mode
		if config.lrd_mode == "random":
			mode = "additive_fgn" if rng.random() < 0.6 else "arfima"
		else:
			mode = config.lrd_mode

		# Choose target
		if config.lrd_target == "random":
			target = _weighted_choice(config.lrd_target_weights, rng)
		else:
			target = config.lrd_target

		if mode == "arfima":
			d = rng.uniform(*config.arfima_d_range)
			memory_process = self._generate_arfima(
				T, d, rng, truncation=config.arfima_truncation
			)
		else:
			# A finite causal fractional filter approximates fGn while preserving
			# prefix invariance. FFT/circulant embedding changes the whole prefix
			# when T changes and is therefore unsuitable for context->horizon data.
			d = float(np.clip(H - 0.5, -0.45, 0.48))
			memory_process = self._generate_fgn(
				T, H, rng, truncation=config.arfima_truncation
			)

		# Only context statistics calibrate a process that affects the context.
		z = _calibration_standardize(memory_process, config)
		amp = max(0.0, float(config.lrd_amplitude_scale))
		level_scale = max(
			float(signal_std), float(config.lrd_signal_std_floor)
		) * amp

		level_component = np.zeros(T)
		vol_component = None

		if target == "level":
			level_component = z * level_scale
		elif target == "volatility":
			vol_component = np.exp(0.5 * amp * z)
		elif target == "both":
			level_component = z * level_scale * 0.7
			vol_component = np.exp(0.5 * (0.3 * amp) * z)

		if metadata is not None:
			metadata["hurst_exponent"] = float(H)
			metadata["lrd_target"] = target
			metadata["lrd_mode"] = mode
			metadata["lrd_amplitude_scale"] = amp
			if mode == "arfima":
				metadata["arfima_d"] = float(d)

		return level_component, vol_component

	@staticmethod
	def _generate_fgn(
			T: int, H: float, rng: np.random.Generator, truncation: int = 100,
	) -> np.ndarray:
		"""Causal finite-memory approximation to fractional Gaussian noise."""
		d = float(np.clip(float(H) - 0.5, -0.45, 0.48))
		n_coeff = min(max(2, int(truncation)), T)
		coeffs = _arfima_coeffs(d, n_coeff)
		eps = rng.normal(0.0, 1.0, size=T)
		return np.convolve(eps, coeffs, mode="full")[:T]

	@staticmethod
	def _generate_arfima(T: int, d: float, rng: np.random.Generator,
						 truncation: int = 100) -> np.ndarray:
		"""Generate ARFIMA(0,d,0) via truncated fractional integration."""
		n_coeff = min(truncation, T)
		pi_coeffs = _arfima_coeffs(d, n_coeff)

		# Generate white noise and apply fractional filter
		eps = rng.normal(0, 1, size=T)
		# Convolve (causal filter)
		result = np.convolve(eps, pi_coeffs[:T], mode="full")[:T]
		return result
