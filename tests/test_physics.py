import numpy as np
import pytest

from physics import (beam_amplitudes, compute_fft, fringe_frequency,
                     fringe_spacing, fringe_visibility, interference_angle,
                     intensity_profile, intensity_two_beams, superposition_field,
                     wavevector)

LAM = 633e-9


def test_geometry_half_angle():
    # two beams d apart after l: each leans arctan(d / 2l) from the axis
    assert interference_angle(0.1, 0.01) == pytest.approx(np.arctan(0.05))
    assert interference_angle(0.1, 0.0) == 0.0
    # small angle: alpha ~ d / 2l
    assert interference_angle(1.0, 1e-3) == pytest.approx(5e-4, rel=1e-6)


def test_fringe_spacing_consistent_with_geometry():
    a = interference_angle(0.5, 2e-3)
    assert fringe_spacing(LAM, a) == pytest.approx(LAM / (2 * np.sin(a)))
    assert fringe_spacing(LAM, a) == pytest.approx(1 / fringe_frequency(LAM, a))
    assert np.isinf(fringe_spacing(LAM, 0.0))


def test_intensity_matches_superposition():
    x = np.linspace(-1e-4, 1e-4, 2001)
    k, a = wavevector(LAM), np.radians(1.0)
    _, _, I = superposition_field(x, 0.8, 0.5, k, a)
    assert I == pytest.approx(intensity_two_beams(x, 0.8, 0.5, k, a))
    # equal amplitudes: I = 2|e|^2 (1 + cos) vs intensity_profile = |e|^2 (1/2 + cos/2)
    assert intensity_two_beams(x, 1, 1, k, a) == pytest.approx(4 * intensity_profile(x, 1, k, a))


def test_visibility():
    assert fringe_visibility(1, 1) == pytest.approx(1.0)
    assert fringe_visibility(1, 0) == pytest.approx(0.0)
    x = np.linspace(-1e-3, 1e-3, 20001)
    I = intensity_two_beams(x, 1.0, 0.5, wavevector(LAM), np.radians(0.2))
    assert (I.max() - I.min()) / (I.max() + I.min()) == pytest.approx(fringe_visibility(1.0, 0.5), rel=1e-3)


def test_fft_peak_is_fringe_frequency():
    a = np.radians(0.5)
    x = np.linspace(-2e-3, 2e-3, 8192)
    I = intensity_profile(x, 1, wavevector(LAM), a)
    f, m = compute_fft(x, I, remove_dc=True)
    assert f[np.argmax(m)] == pytest.approx(fringe_frequency(LAM, a), rel=2e-2)


def test_polarization_amplitudes():
    ea, eb = beam_amplitudes(1.0, np.pi / 4, 0, np.pi / 2, np.pi / 4)
    assert ea == pytest.approx(0.5) and eb == pytest.approx(0.5)
    ea, eb = beam_amplitudes(1.0, np.pi / 4, np.pi / 4, 0, np.pi / 4)
    assert ea == pytest.approx(1.0) and eb == pytest.approx(0.5)
    # crossed arm polarizers with an analyzer at 135 deg: opposite signs, still visible
    ea, eb = beam_amplitudes(1.0, np.pi / 4, 0, np.pi / 2, 3 * np.pi / 4)
    assert ea * eb < 0
