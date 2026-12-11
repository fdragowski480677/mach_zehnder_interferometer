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
    Half-angle α between each beam and the optical axis, so the two beams
    cross at the angle 2α and the fringe period is λ / (2 sin α).

    l — effective arm length (distance along the beam path)
    d — transverse separation of the two beams at the distance l
    Each beam is tilted by arctan(d / 2l) from the axis:
        α = arctan(d / (2 l))        (small d/l: α ≈ d / (2 l))
    """
    return np.arctan2(d, 2 * l)


def fringe_spacing(wavelength, alpha):
    """
    Spatial period of the interference fringes.
    Δx = λ / (2·sin(α))  (exact)
    For small α this reduces to λ / (2α). Parallel beams (α = 0) give inf.
    """
    s = np.abs(np.sin(alpha))
    return np.divide(wavelength, 2 * s, out=np.full(np.shape(s), np.inf), where=s > 0)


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


def intensity_two_beams(x, epsilon_a, epsilon_b, k0, alpha):
    """
    Time-averaged intensity of two plane waves with unequal amplitudes:
    I(x) = |ε_a|² + |ε_b|² + 2 Re(ε_a ε_b*) cos(2 k₀ α x)
    (reduces to intensity_profile for ε_a = ε_b, with a factor 2).
    """
    cross = 2 * np.real(epsilon_a * np.conj(epsilon_b))
    return np.abs(epsilon_a)**2 + np.abs(epsilon_b)**2 + cross * np.cos(2 * k0 * alpha * x)


def fringe_visibility(epsilon_a, epsilon_b):
    """V = (I_max - I_min) / (I_max + I_min) = 2|ε_a||ε_b| / (|ε_a|² + |ε_b|²)."""
    ia, ib = np.abs(epsilon_a)**2, np.abs(epsilon_b)**2
    tot = ia + ib
    return 0.0 if tot == 0 else 2 * np.sqrt(ia * ib) / tot


def superposition_field(x, epsilon_a, epsilon_b, k0, alpha):
    """
    Full complex superposition of two plane waves:
    E(x) = eps_a*exp(i k0 alpha x) + eps_b*exp(-i k0 alpha x)
    Returns (complex amplitude, real part, |amplitude|^2).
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

def compute_fft(x, signal, remove_dc=False):
    """
    Compute the one-sided FFT of a 1-D signal sampled on uniform grid x.
    If remove_dc=True, subtract the mean before transforming.
    Returns (frequencies, magnitudes).
    """
    n = len(x)
    dx = x[1] - x[0]
    sig = signal - np.mean(signal) if remove_dc else signal
    freqs = rfftfreq(n, d=dx)
    spectrum = rfft(sig)
    magnitudes = 2.0 / n * np.abs(spectrum)
    return freqs, magnitudes


def fringe_frequency(wavelength, alpha):
    """
    Theoretical spatial frequency of interference fringes.
    f_fringe = 2*sin(alpha) / lambda
    """
    return 2 * np.sin(alpha) / wavelength


def find_fringe_peaks(freqs, magnitudes, min_freq=1e3, prominence_ratio=0.1):
    """
    Detect local maxima in the FFT spectrum above a noise floor.
    Returns (peak_frequencies, peak_magnitudes).
    """
    from scipy.signal import find_peaks
    mask = freqs > min_freq
    if not np.any(mask):
        return np.array([]), np.array([])
    start_idx = np.argmax(mask)
    mags_trimmed = magnitudes[start_idx:]
    prominence = prominence_ratio * np.max(mags_trimmed) if len(mags_trimmed) > 0 else 0
    peaks, _ = find_peaks(mags_trimmed, prominence=max(prominence, 1e-10))
    return freqs[start_idx + peaks], magnitudes[start_idx + peaks]


# ─── time-dependent fields (oscilloscope) ──────────────────────

def field_a_time(x, t, epsilon_a, k0, alpha, omega):
    """Beam A: Re[eps_a * exp(i(k0*alpha*x - omega*t))]"""
    return epsilon_a * np.cos(k0 * alpha * x - omega * t)


def field_b_time(x, t, epsilon_b, k0, alpha, omega):
    """Beam B: Re[eps_b * exp(i(-k0*alpha*x - omega*t))]"""
    return epsilon_b * np.cos(-k0 * alpha * x - omega * t)


def superposition_time(x, t, epsilon_a, epsilon_b, k0, alpha, omega):
    """
    Full time-dependent superposition of two plane waves.
    Returns (E_total_real, intensity).
    """
    ea = epsilon_a * np.exp(1j * (k0 * alpha * x - omega * t))
    eb = epsilon_b * np.exp(1j * (-k0 * alpha * x - omega * t))
    total = ea + eb
    return np.real(total), np.abs(total)**2


# ─── convenience ────────────────────────────────────────────────

def build_x_axis(x_range, n_points):
    return np.linspace(-x_range, x_range, n_points)

