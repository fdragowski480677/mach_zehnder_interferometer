"""
Mach-Zehnder interferometer — comparison between theory and experiment.
Opens as a child window from the experimental model.
"""

import numpy as np
import pyqtgraph as pg
from scipy.optimize import curve_fit
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSplitter, QFormLayout
)
from PyQt5.QtCore import Qt

from physics import (
    intensity_profile, wavevector, interference_angle,
    compute_fft, fringe_spacing
)


def _theory_model(x, epsilon_i, alpha, offset, wavelength=633e-9):
    """Wrapper for curve_fit: returns I(x) with free epsilon_i, alpha, offset."""
    k0 = wavevector(wavelength)
    return offset + intensity_profile(x, epsilon_i, k0, alpha)


# ─── comparison window ──────────────────────────────────────────

class ComparisonWindow(QMainWindow):
    """Side-by-side and overlay comparison of theory vs experiment."""

    def __init__(self, x_exp, intensity_exp, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Theory vs Experiment — Comparison")
        self.resize(1300, 850)

        self.x_exp = x_exp
        self.intensity_exp = intensity_exp

        pg.setConfigOptions(antialias=True)
        self._build_ui()
        self._run_fit()
        self._plot()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Vertical)

        # overlay plot
        self.overlay_plot = pg.PlotWidget(title="Intensity — Theory vs Experiment")
        self.overlay_plot.setLabel('bottom', 'Position x', units='m')
        self.overlay_plot.setLabel('left', 'Intensity', units='arb.')
        self.overlay_plot.showGrid(x=True, y=True, alpha=0.3)
        self.overlay_plot.addLegend()
        self.exp_curve = self.overlay_plot.plot(pen=pg.mkPen('#4ECDC4', width=1.5), name='Experiment')
        self.theory_curve = self.overlay_plot.plot(pen=pg.mkPen('#FF6B6B', width=2, style=Qt.DashLine), name='Theory (fit)')

        # residuals
        self.residual_plot = pg.PlotWidget(title="Residuals (Experiment − Theory)")
        self.residual_plot.setLabel('bottom', 'Position x', units='m')
        self.residual_plot.setLabel('left', 'ΔI', units='arb.')
        self.residual_plot.showGrid(x=True, y=True, alpha=0.3)
        self.residual_curve = self.residual_plot.plot(pen=pg.mkPen('#C0C0C0', width=1))

        # FFT comparison
        self.fft_plot = pg.PlotWidget(title="FFT — Theory vs Experiment")
        self.fft_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_plot.showGrid(x=True, y=True, alpha=0.3)
        self.fft_plot.addLegend()
        self.fft_exp_curve = self.fft_plot.plot(pen=pg.mkPen('#4ECDC4', width=1.5), name='Experiment')
        self.fft_theory_curve = self.fft_plot.plot(pen=pg.mkPen('#FF6B6B', width=2, style=Qt.DashLine), name='Theory')

        splitter.addWidget(self.overlay_plot)
        splitter.addWidget(self.residual_plot)
        splitter.addWidget(self.fft_plot)
        layout.addWidget(splitter, stretch=3)

        # right: fit results
        info = QWidget()
        info_layout = QVBoxLayout(info)
        info_layout.setAlignment(Qt.AlignTop)

        fit_box = QGroupBox("Fit Results")
        fit_layout = QFormLayout(fit_box)
        self.lbl_eps = QLabel("—")
        self.lbl_alpha = QLabel("—")
        self.lbl_offset = QLabel("—")
        self.lbl_fringe = QLabel("—")
        self.lbl_chi2 = QLabel("—")
        fit_layout.addRow("εᵢ:", self.lbl_eps)
        fit_layout.addRow("α:", self.lbl_alpha)
        fit_layout.addRow("Offset:", self.lbl_offset)
        fit_layout.addRow("Fringe Δx:", self.lbl_fringe)
        fit_layout.addRow("χ² / ndf:", self.lbl_chi2)
        info_layout.addWidget(fit_box)

        info_layout.addStretch()
        layout.addWidget(info, stretch=1)

    @staticmethod
    def _initial_guess(x, y, wavelength=633e-9):
        """Start the fit from the FFT peak: the model oscillates quickly in alpha,
        so a fixed starting alpha often lands in a wrong local minimum."""
        f, m = compute_fft(x, y, remove_dc=True)
        f_peak = f[np.argmax(m[1:]) + 1] if len(f) > 2 else 0.0
        alpha0 = np.arcsin(np.clip(f_peak * wavelength / 2, 1e-6, 0.5))
        eps0 = np.sqrt(max(np.ptp(y), 1e-12))
        return [eps0, alpha0, float(np.min(y))]

    def _run_fit(self):
        x = self.x_exp
        y = self.intensity_exp
        try:
            popt, pcov = curve_fit(
                _theory_model, x, y,
                p0=self._initial_guess(x, y),
                bounds=([0, 1e-6, -np.inf], [np.inf, 0.5, np.inf]),
                maxfev=10000
            )
            self._fit_eps, self._fit_alpha, self._fit_offset = popt
            perr = np.sqrt(np.diag(pcov))
            self._fit_err = perr

            y_fit = _theory_model(x, *popt)
            residuals = y - y_fit
            self._residuals = residuals
            ndf = len(y) - len(popt)
            self._chi2_ndf = np.sum(residuals**2) / ndf if ndf > 0 else float('inf')
            self._y_theory = y_fit
            self._fit_ok = True
        except Exception as e:
            self._fit_ok = False
            self._fit_err_msg = str(e)
            self._y_theory = np.zeros_like(y)
            self._residuals = y.copy()

    def _plot(self):
        x = self.x_exp
        self.exp_curve.setData(x, self.intensity_exp)
        self.theory_curve.setData(x, self._y_theory)
        self.residual_curve.setData(x, self._residuals)

        f_exp, m_exp = compute_fft(x, self.intensity_exp)
        f_th, m_th = compute_fft(x, self._y_theory)
        self.fft_exp_curve.setData(f_exp, m_exp)
        self.fft_theory_curve.setData(f_th, m_th)

        if self._fit_ok:
            self.lbl_eps.setText(f"{self._fit_eps:.4f} ± {self._fit_err[0]:.4f}")
            self.lbl_alpha.setText(f"{self._fit_alpha:.6f} rad  ({np.degrees(self._fit_alpha):.4f}°)")
            self.lbl_offset.setText(f"{self._fit_offset:.4f}")
            dx = fringe_spacing(633e-9, self._fit_alpha)
            self.lbl_fringe.setText(f"{dx*1e6:.3f} μm")
            self.lbl_chi2.setText(f"{self._chi2_ndf:.4f}")
        else:
            self.lbl_eps.setText(f"Fit failed: {self._fit_err_msg}")
