"""
Mach-Zehnder interferometer — core physics calculations.
All functions are pure (no GUI), reusable across theoretical and experimental modules.
"""

import numpy as np
from scipy.fft import rfft, rfftfreq


# ─── wave optics ────────────────────────────────────────────────

def wavevector(wavelength):
    """k₀ = 2π / λ"""
    return 2 * np.pi / wavelength


def interference_angle(l, d):
    """
    Half-angle between the two beams at the observation plane.
    α = 2·(pi/2 - arctan(2l / d))
    l — effective arm length (distance along beam path)
    d — transverse beam separation at the splitter
    For small l/d: α ≈ l/d
    """
    return 2 * (np.pi/2 - np.arctan(2 * l / d))


def fringe_spacing(wavelength, alpha):
    """
    Spatial period of the interference fringes.
    Δx = λ / (2·sin(α))  (exact)
    For small α this reduces to λ / (2α).
    """
    return wavelength / (2 * np.sin(alpha))


# ─── field & intensity ──────────────────────────────────────────

def electric_field_envelope(x, epsilon_i, k0, alpha):
    """
    Envelope of the superposed electric field:
    ε(x) = εᵢ · cos(k₀ α x)
    """
    return epsilon_i * np.cos(k0 * alpha * x)


def intensity_profile(x, epsilon_i, k0, alpha):
    """
    Time-averaged intensity (proportional to |ε|²):
    I(x) = |εᵢ|² · (1/2 + 1/2 · cos(2 k₀ α x))
    """
    return np.abs(epsilon_i)**2 * (0.5 + 0.5 * np.cos(2 * k0 * alpha * x))


def electric_field_full(x, t, epsilon_i, k0, alpha, omega):
    """
    Full oscillating electric field (real part):
    E(x,t) = Re[ εᵢ·cos(k₀ α x) · exp(i(k₀ x − ω t)) ]
    Mostly for visualization; detectors see only the intensity.
    """
    envelope = electric_field_envelope(x, epsilon_i, k0, alpha)
    return np.real(envelope * np.exp(1j * (k0 * x - omega * t)))


def beam_field_a(x, epsilon_i, k0, alpha):
    """
    Individual beam a (positive transverse wavevector):
    E_a(x) = εᵢ · cos(k₀ α x)
    (real part of εᵢ·exp(i k₀ α x))
    """
    return epsilon_i * np.cos(k0 * alpha * x)


def beam_field_b(x, epsilon_i, k0, alpha):
    """
    Individual beam b (negative transverse wavevector):
    E_b(x) = εᵢ · cos(-k₀ α x) = εᵢ · cos(k₀ α x)
    Same profile (symmetric), but physically propagates in the opposite transverse direction.
    For visualization with a small phase offset δ to distinguish them.
    """
    return epsilon_i * np.cos(k0 * alpha * x)


def superposition_field(x, epsilon_a, epsilon_b, k0, alpha):
    """
    Full complex superposition of two plane waves:
    E(x) = εₐ·exp(i k₀ α x) + εᵦ·exp(-i k₀ α x)
    Returns (complex amplitude, real part, |amplitude|²).
    """
    field_complex = epsilon_a * np.exp(1j * k0 * alpha * x) + \
                    epsilon_b * np.exp(-1j * k0 * alpha * x)
    return field_complex, np.real(field_complex), np.abs(field_complex)**2


# ─── polarization (Malus's law) ─────────────────────────────────

def polarizer_transmission(theta_in, theta_pol):
    """
    Amplitude transmission through a polarizer (Malus's law).
    theta_in  — polarization angle of incoming light (rad)
    theta_pol — transmission axis angle of the polarizer (rad)
    Returns amplitude factor cos(theta_pol - theta_in).
    """
    return np.cos(theta_pol - theta_in)


def beam_amplitudes(epsilon_0, theta_initial, theta_pol_a, theta_pol_b, theta_final):
    """
    Compute effective amplitudes in each arm of the MZ interferometer.

    Setup: initial polarizer at theta_initial (typically pi/4),
    arm A polarizer at theta_pol_a, arm B polarizer at theta_pol_b,
    final polarizer at theta_final before the camera.

    Returns (epsilon_a, epsilon_b).
    """
    # through initial polarizer → beam splitter → arm polarizer → recombine → final polarizer
    eps_a = epsilon_0 * polarizer_transmission(theta_initial, theta_pol_a) * \
            polarizer_transmission(theta_pol_a, theta_final)
    eps_b = epsilon_0 * polarizer_transmission(theta_initial, theta_pol_b) * \
            polarizer_transmission(theta_pol_b, theta_final)
    return eps_a, eps_b


# ─── Fourier analysis ──────────────────────────────────────────

def compute_fft(x, signal):
    """
    Compute the one-sided FFT of a 1-D signal sampled on uniform grid x.
    Returns (frequencies, magnitudes).
    """
    n = len(x)
    dx = x[1] - x[0]
    freqs = rfftfreq(n, d=dx)
    spectrum = rfft(signal)
    magnitudes = 2.0 / n * np.abs(spectrum)
    return freqs, magnitudes


# ─── convenience ────────────────────────────────────────────────

def default_parameters():
    """Sensible starting values for a HeNe-like setup."""
    return {
        'wavelength': 633e-9,   # m  (HeNe red)
        'l': 0.10,              # m  arm length
        'd': 0.05,              # m  beam separation
        'epsilon_i': 1.0,       # arb. units
        'x_range': 20e-6,       # m  half-width of observation window
        'n_points': 2048,
    }


def build_x_axis(x_range, n_points):
    return np.linspace(-x_range, x_range, n_points)
