"""
Fringe analysis — detect, measure, and statistically characterize
interference fringes from camera frames.

All functions are pure (no GUI), reusable from both experimental model tabs.
"""

import numpy as np
from scipy.signal import find_peaks
from physics import compute_fft, fringe_frequency


# ─── single-frame analysis ──────────────────────────────────────

def extract_profile(frame_2d, axis='horizontal', row_range=None):
    """
    Collapse a 2D camera frame to a 1D intensity profile.

    axis='horizontal' — average over rows (vertical collapse)
    axis='vertical'   — average over columns (horizontal collapse)
    row_range=(start, end) — optional, only average rows in this range
    """
    if frame_2d.ndim == 1:
        return frame_2d.astype(float)

    if axis == 'horizontal':
        if row_range is not None:
            region = frame_2d[row_range[0]:row_range[1], :]
        else:
            region = frame_2d
        return np.mean(region, axis=0).astype(float)
    else:
        if row_range is not None:
            region = frame_2d[:, row_range[0]:row_range[1]]
        else:
            region = frame_2d
        return np.mean(region, axis=1).astype(float)


def find_fringe_positions(x, intensity, min_distance_um=1.0, prominence_frac=0.1):
    """
    Detect positions of intensity maxima (bright fringes).

    Parameters
    ----------
    x : array — spatial positions (m)
    intensity : array — intensity profile
    min_distance_um : float — minimum distance between peaks in micrometers
    prominence_frac : float — fraction of max intensity used as prominence threshold

    Returns
    -------
    peak_x : array — positions of detected maxima
    peak_I : array — intensities at those positions
    peak_indices : array — indices into the original arrays
    """
    dx = abs(x[1] - x[0]) if len(x) > 1 else 1
    min_dist_px = max(1, int(min_distance_um * 1e-6 / dx))
    prominence = prominence_frac * (np.max(intensity) - np.min(intensity))

    indices, props = find_peaks(intensity, distance=min_dist_px,
                                 prominence=max(prominence, 1e-10))
    return x[indices], intensity[indices], indices


def find_valley_positions(x, intensity, min_distance_um=1.0, prominence_frac=0.1):
    """Detect positions of intensity minima (dark fringes)."""
    peak_x, peak_I, indices = find_fringe_positions(
        x, -intensity, min_distance_um, prominence_frac
    )
    return peak_x, intensity[indices], indices


def measure_fringe_spacing(peak_positions):
    """
    Compute fringe spacing (Δx) and its uncertainty from detected peak positions.

    Returns
    -------
    dict with keys:
        'spacings' — array of individual Δx values
        'mean'     — mean Δx
        'std'      — standard deviation
        'sem'      — standard error of the mean
        'n_fringes' — number of spacings measured
    """
    if len(peak_positions) < 2:
        return {'spacings': np.array([]), 'mean': np.nan, 'std': np.nan,
                'sem': np.nan, 'n_fringes': 0}

    spacings = np.diff(np.sort(peak_positions))
    n = len(spacings)
    mean = np.mean(spacings)
    std = np.std(spacings, ddof=1) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 0 else 0.0

    return {
        'spacings': spacings,
        'mean': mean,
        'std': std,
        'sem': sem,
        'n_fringes': n
    }


def measure_fringe_intensity(x, intensity, peak_positions):
    """
    Measure max and min intensities at fringe peaks and valleys.

    Returns
    -------
    dict with 'I_max_mean', 'I_max_std', 'I_min_mean', 'I_min_std', 'visibility'
    """
    _, I_peaks, _ = find_fringe_positions(x, intensity)
    _, I_valleys, _ = find_valley_positions(x, intensity)

    I_max = np.mean(I_peaks) if len(I_peaks) > 0 else np.nan
    I_max_std = np.std(I_peaks) if len(I_peaks) > 1 else 0.0
    I_min = np.mean(I_valleys) if len(I_valleys) > 0 else np.nan
    I_min_std = np.std(I_valleys) if len(I_valleys) > 1 else 0.0

    # fringe visibility V = (I_max - I_min) / (I_max + I_min)
    if I_max + I_min > 0:
        visibility = (I_max - I_min) / (I_max + I_min)
    else:
        visibility = np.nan

    return {
        'I_max_mean': I_max,
        'I_max_std': I_max_std,
        'I_min_mean': I_min,
        'I_min_std': I_min_std,
        'visibility': visibility
    }


def fft_fringe_frequency(x, intensity):
    """
    FFT-based fringe frequency detection with DC removal.

    Returns
    -------
    dict with 'freqs', 'magnitudes', 'peak_freq', 'peak_mag', 'all_peaks'
    """
    freqs, mags = compute_fft(x, intensity, remove_dc=True)

    # find dominant peak (skip very low frequencies)
    from physics import find_fringe_peaks as _find_peaks
    pk_f, pk_m = _find_peaks(freqs, mags)

    peak_freq = pk_f[np.argmax(pk_m)] if len(pk_f) > 0 else np.nan
    peak_mag = pk_m[np.argmax(pk_m)] if len(pk_m) > 0 else np.nan

    return {
        'freqs': freqs,
        'magnitudes': mags,
        'peak_freq': peak_freq,
        'peak_mag': peak_mag,
        'all_peak_freqs': pk_f,
        'all_peak_mags': pk_m
    }


def analyze_single_frame(x, intensity):
    """
    Full analysis of a single intensity profile.

    Returns dict with fringe spacing, intensity stats, FFT results.
    """
    peak_x, peak_I, _ = find_fringe_positions(x, intensity)
    spacing = measure_fringe_spacing(peak_x)
    intensities = measure_fringe_intensity(x, intensity, peak_x)
    fft_result = fft_fringe_frequency(x, intensity)

    return {
        'n_peaks': len(peak_x),
        'peak_positions': peak_x,
        'peak_intensities': peak_I,
        **spacing,
        **intensities,
        'fft_peak_freq': fft_result['peak_freq'],
        'fft_peak_mag': fft_result['peak_mag'],
        'fft': fft_result
    }


# ─── multi-frame statistics (Mode 1: N photos) ─────────────────

def analyze_frame_set(frames, x):
    """
    Analyze a set of frames (each a 1D or 2D array).
    Returns per-frame results and overall statistics.
    """
    results = []
    dx_values = []
    f_values = []
    vis_values = []

    for frame in frames:
        profile = extract_profile(frame) if frame.ndim == 2 else frame
        r = analyze_single_frame(x, profile)
        results.append(r)

        if not np.isnan(r['mean']):
            dx_values.append(r['mean'])
        if not np.isnan(r['fft_peak_freq']):
            f_values.append(r['fft_peak_freq'])
        if not np.isnan(r['visibility']):
            vis_values.append(r['visibility'])

    stats = {
        'n_frames': len(frames),
        'dx': compute_statistics(np.array(dx_values)) if dx_values else None,
        'fft_freq': compute_statistics(np.array(f_values)) if f_values else None,
        'visibility': compute_statistics(np.array(vis_values)) if vis_values else None,
        'per_frame': results
    }
    return stats


def compute_statistics(values):
    """
    Compute statistical summary of a 1D array of measurements.

    Returns dict with mean, std, sem, confidence_95, n.
    """
    n = len(values)
    if n == 0:
        return {'mean': np.nan, 'std': np.nan, 'sem': np.nan,
                'ci95': np.nan, 'n': 0}

    mean = np.mean(values)
    std = np.std(values, ddof=1) if n > 1 else 0.0
    sem = std / np.sqrt(n)
    # 95% confidence interval (t-distribution approximation for large n)
    from scipy.stats import t as t_dist
    if n > 1:
        t_val = t_dist.ppf(0.975, df=n-1)
        ci95 = t_val * sem
    else:
        ci95 = np.nan

    return {
        'mean': mean,
        'std': std,
        'sem': sem,
        'ci95': ci95,
        'n': n
    }


def chi_squared_test(measured, expected, uncertainties):
    """
    Chi-squared goodness of fit.

    Returns chi2, chi2_ndf, n_dof.
    """
    measured = np.asarray(measured)
    expected = np.asarray(expected)
    uncertainties = np.asarray(uncertainties)

    mask = uncertainties > 0
    if not np.any(mask):
        return np.nan, np.nan, 0

    residuals = (measured[mask] - expected[mask]) / uncertainties[mask]
    chi2 = np.sum(residuals**2)
    n_dof = np.sum(mask) - 1
    chi2_ndf = chi2 / n_dof if n_dof > 0 else np.nan

    return chi2, chi2_ndf, int(n_dof)


# ─── continuous recording analysis (Mode 2) ────────────────────

def analyze_time_series(frames, timestamps, x):
    """
    Analyze frames captured over time.

    Returns per-frame results + time-series of Δx(t), f(t), V(t).
    """
    dx_t = []
    f_t = []
    vis_t = []
    t_valid = []

    for frame, t in zip(frames, timestamps):
        profile = extract_profile(frame) if frame.ndim == 2 else frame
        r = analyze_single_frame(x, profile)

        if not np.isnan(r['mean']):
            dx_t.append(r['mean'])
            t_valid.append(t)
        if not np.isnan(r['fft_peak_freq']):
            f_t.append(r['fft_peak_freq'])
        if not np.isnan(r['visibility']):
            vis_t.append(r['visibility'])

    return {
        'timestamps': np.array(t_valid),
        'dx_series': np.array(dx_t),
        'freq_series': np.array(f_t),
        'visibility_series': np.array(vis_t),
        'dx_stats': compute_statistics(np.array(dx_t)),
        'freq_stats': compute_statistics(np.array(f_t)),
        'vis_stats': compute_statistics(np.array(vis_t)),
    }


def allan_variance(time_series, max_tau_factor=0.3):
    """
    Compute Allan variance for noise characterization.

    Parameters
    ----------
    time_series : array — equally-spaced measurements
    max_tau_factor : float — use averaging windows up to this fraction of total length

    Returns
    -------
    taus : array — averaging times (in sample units)
    avars : array — Allan variance at each tau
    """
    n = len(time_series)
    if n < 3:
        return np.array([]), np.array([])

    max_m = max(2, int(n * max_tau_factor))
    taus = []
    avars = []

    for m in range(1, max_m):
        # number of clusters
        n_clusters = n // m
        if n_clusters < 2:
            break
        # cluster means
        clusters = np.array([np.mean(time_series[i*m:(i+1)*m])
                             for i in range(n_clusters)])
        diffs = np.diff(clusters)
        avar = 0.5 * np.mean(diffs**2)
        taus.append(m)
        avars.append(avar)

    return np.array(taus), np.array(avars)
