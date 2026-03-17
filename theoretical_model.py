"""
Mach-Zehnder interferometer — interactive theoretical model.
Two linked tabs: (1) Wave Superposition, (2) MZ Interferometer Geometry.
Alpha from MZ geometry feeds into the Superposition tab (with optional override).
Run standalone: python theoretical_model.py
"""

import sys
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSlider, QCheckBox, QPushButton,
    QDoubleSpinBox, QFormLayout, QSplitter, QTabWidget, QScrollArea
)
from PyQt5.QtCore import Qt, pyqtSignal

from physics import (
    wavevector, interference_angle, intensity_profile,
    electric_field_envelope, compute_fft, fringe_spacing,
    superposition_field, beam_amplitudes, build_x_axis
)


# ─── parameter widget (slider + spinbox) ────────────────────────

class ParamControl(QWidget):
    """Slider + spinbox combo with bidirectional sync."""
    changed = pyqtSignal()

    def __init__(self, label, unit, min_val, max_val, default,
                 decimals=4, steps=500, parent=None):
        super().__init__(parent)
        self.min_val = min_val
        self.max_val = max_val
        self.steps = steps
        self._block = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.name_label = QLabel(f"{label}:")
        self.name_label.setFixedWidth(70)
        layout.addWidget(self.name_label)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(steps)
        self.slider.setValue(self._val_to_tick(default))
        self.slider.setTickPosition(QSlider.TicksBelow)
        layout.addWidget(self.slider, stretch=1)

        self.spinbox = QDoubleSpinBox()
        self.spinbox.setRange(min_val, max_val)
        self.spinbox.setDecimals(decimals)
        self.spinbox.setValue(default)
        self.spinbox.setSuffix(f" {unit}")
        self.spinbox.setFixedWidth(150)
        self.spinbox.setSingleStep((max_val - min_val) / steps)
        layout.addWidget(self.spinbox)

        self.slider.valueChanged.connect(self._slider_moved)
        self.spinbox.valueChanged.connect(self._spinbox_changed)

    def _val_to_tick(self, val):
        frac = (val - self.min_val) / (self.max_val - self.min_val)
        return int(max(0, min(self.steps, frac * self.steps)))

    def _tick_to_val(self, tick):
        return self.min_val + (tick / self.steps) * (self.max_val - self.min_val)

    def _slider_moved(self, tick):
        if self._block:
            return
        self._block = True
        self.spinbox.setValue(self._tick_to_val(tick))
        self._block = False
        self.changed.emit()

    def _spinbox_changed(self, val):
        if self._block:
            return
        self._block = True
        self.slider.setValue(self._val_to_tick(val))
        self._block = False
        self.changed.emit()

    def value(self):
        return self.spinbox.value()

    def set_value(self, val):
        self._block = True
        self.spinbox.setValue(val)
        self.slider.setValue(self._val_to_tick(val))
        self._block = False


def make_scroll_ctrl(ctrl_layout):
    """Wrap a layout in a QScrollArea widget."""
    inner = QWidget()
    inner.setLayout(ctrl_layout)
    scroll = QScrollArea()
    scroll.setWidget(inner)
    scroll.setWidgetResizable(True)
    scroll.setMinimumWidth(340)
    scroll.setMaximumWidth(420)
    return scroll


def make_scroll_plots(plots, plot_height=280):
    """Put plots in a vertical scrollable area with fixed height per plot."""
    inner = QWidget()
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    for p in plots:
        p.setMinimumHeight(plot_height)
        p.setMaximumHeight(plot_height)
        lay.addWidget(p)
    inner.setMinimumHeight(plot_height * len(plots) + 4 * len(plots))
    scroll = QScrollArea()
    scroll.setWidget(inner)
    scroll.setWidgetResizable(True)
    return scroll


def add_view_buttons(layout, plots):
    row = QHBoxLayout()
    btn_center = QPushButton("Center View")
    btn_fit = QPushButton("Fit to Data")

    def center_all():
        for p in plots:
            vr = p.viewRange()
            xh = (vr[0][1] - vr[0][0]) / 2
            yh = (vr[1][1] - vr[1][0]) / 2
            p.setRange(xRange=(-xh, xh), yRange=(-yh, yh), padding=0)

    def fit_all():
        for p in plots:
            p.enableAutoRange()

    btn_center.clicked.connect(center_all)
    btn_fit.clicked.connect(fit_all)
    row.addWidget(btn_center)
    row.addWidget(btn_fit)
    layout.addLayout(row)


# ─── Tab 1: Wave Superposition ──────────────────────────────────

class SuperpositionTab(QWidget):
    """
    Two-beam superposition E_a + E_b with polarization-derived amplitudes.
    Alpha is received from the MZ Geometry tab (linked), with optional override.
    """

    def __init__(self):
        super().__init__()
        self._mz_alpha_deg = 5.0  # default, will be overwritten by MZ tab
        layout = QHBoxLayout(self)

        # ── plots (left, scrollable area — ~3 visible, scroll for rest) ──
        self.field_plot = pg.PlotWidget(title="Electric Fields: E_a(x), E_b(x), E_total(x)")
        self.field_plot.setLabel('bottom', 'Position x', units='m')
        self.field_plot.setLabel('left', 'E', units='arb.')
        self.field_plot.showGrid(x=True, y=True, alpha=0.3)
        self.field_plot.addLegend(offset=(10, 10))
        self.curve_ea = self.field_plot.plot(pen=pg.mkPen('#5599FF', width=1), name='E_a')
        self.curve_eb = self.field_plot.plot(pen=pg.mkPen('#FF9955', width=1), name='E_b')
        self.curve_etot = self.field_plot.plot(pen=pg.mkPen('#FFFFFF', width=2), name='E_total')

        self.intensity_plot = pg.PlotWidget(title="Intensity |E(x)|^2")
        self.intensity_plot.setLabel('bottom', 'Position x', units='m')
        self.intensity_plot.setLabel('left', 'Intensity', units='arb.')
        self.intensity_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_I = self.intensity_plot.plot(pen=pg.mkPen('#FF6B6B', width=2))

        self.fft_ea_plot = pg.PlotWidget(title="FFT of E_a(x)")
        self.fft_ea_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_ea_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_ea_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_fft_ea = self.fft_ea_plot.plot(pen=pg.mkPen('#5599FF', width=2))

        self.fft_eb_plot = pg.PlotWidget(title="FFT of E_b(x)")
        self.fft_eb_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_eb_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_eb_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_fft_eb = self.fft_eb_plot.plot(pen=pg.mkPen('#FF9955', width=2))

        self.fft_field_plot = pg.PlotWidget(title="FFT of E_total(x)")
        self.fft_field_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_field_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_field_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_fft_field = self.fft_field_plot.plot(pen=pg.mkPen('#55CCFF', width=2))

        self.fft_plot = pg.PlotWidget(title="FFT of Intensity")
        self.fft_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_fft = self.fft_plot.plot(pen=pg.mkPen('#FFE66D', width=2))

        all_plots = [self.field_plot, self.intensity_plot,
                     self.fft_ea_plot, self.fft_eb_plot,
                     self.fft_field_plot, self.fft_plot]
        layout.addWidget(make_scroll_plots(all_plots), stretch=3)

        # ── controls (right, scrollable) ──
        ctrl_layout = QVBoxLayout()
        ctrl_layout.setAlignment(Qt.AlignTop)

        # alpha from MZ / override
        alpha_box = QGroupBox("Beam Angle")
        alpha_lay = QVBoxLayout(alpha_box)
        self.lbl_mz_alpha = QLabel("From MZ geometry: --")
        alpha_lay.addWidget(self.lbl_mz_alpha)
        self.cb_override_alpha = QCheckBox("Override alpha manually")
        alpha_lay.addWidget(self.cb_override_alpha)
        self.sl_alpha = ParamControl("alpha", "deg", 0.001, 30.0, 5.0, decimals=3)
        self.sl_alpha.setEnabled(False)
        alpha_lay.addWidget(self.sl_alpha)
        ctrl_layout.addWidget(alpha_box)

        # wavelength
        wave_box = QGroupBox("Wavelength")
        wave_lay = QVBoxLayout(wave_box)
        self.sl_wavelength = ParamControl("lambda", "nm", 400, 800, 633, decimals=1)
        wave_lay.addWidget(self.sl_wavelength)
        ctrl_layout.addWidget(wave_box)

        # polarization
        pol_box = QGroupBox("Polarization Angles")
        pol_lay = QVBoxLayout(pol_box)
        self.sl_eps0 = ParamControl("E_0", "arb.", 0.1, 5.0, 1.0, decimals=3)
        self.sl_theta_init = ParamControl("theta_in", "deg", 0, 180, 45, decimals=1)
        self.sl_theta_a = ParamControl("theta_C_a", "deg", 0, 180, 0, decimals=1)
        self.sl_theta_b = ParamControl("theta_C_b", "deg", 0, 180, 90, decimals=1)
        self.sl_theta_final = ParamControl("theta_out", "deg", 0, 180, 45, decimals=1)
        for sl in [self.sl_eps0, self.sl_theta_init, self.sl_theta_a,
                    self.sl_theta_b, self.sl_theta_final]:
            pol_lay.addWidget(sl)
        ctrl_layout.addWidget(pol_box)

        # derived amplitudes display
        amp_box = QGroupBox("Derived Amplitudes")
        amp_lay = QVBoxLayout(amp_box)
        self.lbl_eps_a = QLabel("eps_a = ?")
        self.lbl_eps_b = QLabel("eps_b = ?")
        amp_lay.addWidget(self.lbl_eps_a)
        amp_lay.addWidget(self.lbl_eps_b)
        ctrl_layout.addWidget(amp_box)

        # x range
        range_box = QGroupBox("Observation")
        range_lay = QVBoxLayout(range_box)
        self.sl_xrange = ParamControl("x range", "um", 1, 200, 20, decimals=1)
        range_lay.addWidget(self.sl_xrange)
        ctrl_layout.addWidget(range_box)

        # axis options
        axis_box = QGroupBox("Axis Options")
        ax_layout = QFormLayout(axis_box)
        self.cb_I_log = QCheckBox("Log scale")
        ax_layout.addRow("Intensity Y:", self.cb_I_log)
        self.cb_fft_log = QCheckBox("Log scale")
        ax_layout.addRow("FFT Y:", self.cb_fft_log)
        ctrl_layout.addWidget(axis_box)

        # view
        view_box = QGroupBox("View")
        view_lay = QVBoxLayout(view_box)
        add_view_buttons(view_lay, [self.field_plot, self.intensity_plot,
                                     self.fft_ea_plot, self.fft_eb_plot,
                                     self.fft_field_plot, self.fft_plot])
        ctrl_layout.addWidget(view_box)

        # info
        info_box = QGroupBox("Derived Quantities")
        info_lay = QVBoxLayout(info_box)
        self.lbl_k0 = QLabel("k_0 = ?")
        self.lbl_fringe = QLabel("\u0394x = ?")
        self.lbl_fringe_approx = QLabel("\u0394x (small angle) = ?")
        self.lbl_alpha_val = QLabel("alpha = ?")
        info_lay.addWidget(self.lbl_k0)
        info_lay.addWidget(self.lbl_fringe)
        info_lay.addWidget(self.lbl_fringe_approx)
        info_lay.addWidget(self.lbl_alpha_val)
        ctrl_layout.addWidget(info_box)

        ctrl_layout.addStretch()
        layout.addWidget(make_scroll_ctrl(ctrl_layout))

        # connect signals
        for sl in [self.sl_wavelength, self.sl_alpha, self.sl_eps0,
                    self.sl_theta_init, self.sl_theta_a, self.sl_theta_b,
                    self.sl_theta_final, self.sl_xrange]:
            sl.changed.connect(self._update)
        self.cb_I_log.stateChanged.connect(self._update)
        self.cb_fft_log.stateChanged.connect(self._update)
        self.cb_override_alpha.stateChanged.connect(self._on_override_toggled)

        self._update()

    def _on_override_toggled(self, state):
        override = bool(state)
        self.sl_alpha.setEnabled(override)
        if not override:
            self.sl_alpha.set_value(self._mz_alpha_deg)
        self._update()

    def receive_alpha(self, alpha_deg):
        """Called by the MZ Geometry tab when alpha changes."""
        self._mz_alpha_deg = alpha_deg
        self.lbl_mz_alpha.setText(f"From MZ geometry: {alpha_deg:.4f} deg")
        if not self.cb_override_alpha.isChecked():
            self.sl_alpha.set_value(alpha_deg)
            self._update()

    def _update(self):
        lam = self.sl_wavelength.value() * 1e-9
        alpha = np.radians(self.sl_alpha.value())
        eps0 = self.sl_eps0.value()
        th_in = np.radians(self.sl_theta_init.value())
        th_a = np.radians(self.sl_theta_a.value())
        th_b = np.radians(self.sl_theta_b.value())
        th_out = np.radians(self.sl_theta_final.value())
        x_range = self.sl_xrange.value() * 1e-6
        n = 4096

        k0 = wavevector(lam)
        x = build_x_axis(x_range, n)

        # amplitudes from polarization
        eps_a, eps_b = beam_amplitudes(eps0, th_in, th_a, th_b, th_out)
        self.lbl_eps_a.setText(f"eps_a = {eps_a:.4f}")
        self.lbl_eps_b.setText(f"eps_b = {eps_b:.4f}")

        # individual beams (real parts of plane waves)
        ea = eps_a * np.cos(k0 * alpha * x)
        eb = eps_b * np.cos(-k0 * alpha * x)

        # full superposition
        _, e_real, I = superposition_field(x, eps_a, eps_b, k0, alpha)

        self.curve_ea.setData(x, ea)
        self.curve_eb.setData(x, eb)
        self.curve_etot.setData(x, e_real)

        self.curve_I.setData(x, I)
        self.intensity_plot.setLogMode(x=False, y=self.cb_I_log.isChecked())

        # FFT of individual beams
        f_ea, m_ea = compute_fft(x, ea)
        self.curve_fft_ea.setData(f_ea, m_ea)
        self.fft_ea_plot.setLogMode(x=False, y=self.cb_fft_log.isChecked())

        f_eb, m_eb = compute_fft(x, eb)
        self.curve_fft_eb.setData(f_eb, m_eb)
        self.fft_eb_plot.setLogMode(x=False, y=self.cb_fft_log.isChecked())

        # FFT of total E field
        f_e, m_e = compute_fft(x, e_real)
        self.curve_fft_field.setData(f_e, m_e)
        self.fft_field_plot.setLogMode(x=False, y=self.cb_fft_log.isChecked())

        # FFT of intensity
        f_I, m_I = compute_fft(x, I)
        self.curve_fft.setData(f_I, m_I)
        self.fft_plot.setLogMode(x=False, y=self.cb_fft_log.isChecked())

        # info labels
        self.lbl_k0.setText(f"k_0 = {k0:.2e} 1/m")
        alpha_deg = np.degrees(alpha)
        self.lbl_alpha_val.setText(f"alpha = {alpha_deg:.4f} deg ({alpha:.6f} rad)")
        if alpha > 1e-8:
            dx = fringe_spacing(lam, alpha)
            dx_approx = lam / (2 * alpha)
            self.lbl_fringe.setText(f"\u0394x = {dx*1e6:.3f} \u03bcm")
            self.lbl_fringe_approx.setText(f"\u0394x (small \u03b1) \u2248 {dx_approx*1e6:.3f} \u03bcm")
        else:
            self.lbl_fringe.setText("\u0394x = \u221e (parallel beams)")
            self.lbl_fringe_approx.setText("\u0394x (small \u03b1) = \u221e")


# ─── Tab 2: MZ Interferometer Geometry ─────────────────────────

class MZGeometryTab(QWidget):
    """
    Intensity, envelope, and FFT with alpha derived from MZ geometry (l, d).
    Emits alpha_changed signal to link to the Superposition tab.
    """
    alpha_changed = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)

        # ── plots ──
        splitter = QSplitter(Qt.Vertical)

        self.intensity_plot = pg.PlotWidget(title="Intensity I(x) -- MZ Geometry")
        self.intensity_plot.setLabel('bottom', 'Position x', units='m')
        self.intensity_plot.setLabel('left', 'Intensity', units='arb.')
        self.intensity_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_I = self.intensity_plot.plot(pen=pg.mkPen('#FF6B6B', width=2))

        self.envelope_plot = pg.PlotWidget(title="Electric Field Envelope E(x)")
        self.envelope_plot.setLabel('bottom', 'Position x', units='m')
        self.envelope_plot.setLabel('left', 'Amplitude', units='arb.')
        self.envelope_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_env = self.envelope_plot.plot(pen=pg.mkPen('#4ECDC4', width=2))

        self.fft_plot = pg.PlotWidget(title="FFT of Intensity")
        self.fft_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve_fft = self.fft_plot.plot(pen=pg.mkPen('#FFE66D', width=2))

        splitter.addWidget(self.intensity_plot)
        splitter.addWidget(self.envelope_plot)
        splitter.addWidget(self.fft_plot)
        layout.addWidget(splitter, stretch=3)

        # ── controls (scrollable) ──
        ctrl_layout = QVBoxLayout()
        ctrl_layout.setAlignment(Qt.AlignTop)

        geom_box = QGroupBox("MZ Geometry")
        geom_lay = QVBoxLayout(geom_box)
        self.sl_wavelength = ParamControl("lambda", "nm", 400, 800, 633, decimals=1)
        self.sl_arm = ParamControl("l (arm)", "cm", 1, 50, 10, decimals=2)
        self.sl_sep = ParamControl("d (sep)", "mm", 0.5, 50, 5, decimals=2)
        self.sl_epsilon = ParamControl("E_i", "arb.", 0.1, 5.0, 1.0, decimals=3)
        self.sl_xrange = ParamControl("x range", "um", 1, 200, 20, decimals=1)
        for sl in [self.sl_wavelength, self.sl_arm, self.sl_sep,
                    self.sl_epsilon, self.sl_xrange]:
            geom_lay.addWidget(sl)
        ctrl_layout.addWidget(geom_box)

        # axis options
        axis_box = QGroupBox("Axis Options")
        ax_layout = QFormLayout(axis_box)
        self.cb_I_log = QCheckBox("Log scale")
        ax_layout.addRow("Intensity Y:", self.cb_I_log)
        self.cb_fft_log = QCheckBox("Log scale")
        ax_layout.addRow("FFT Y:", self.cb_fft_log)
        self.cb_fft_xlog = QCheckBox("Log scale")
        ax_layout.addRow("FFT X:", self.cb_fft_xlog)
        ctrl_layout.addWidget(axis_box)

        # view
        view_box = QGroupBox("View")
        view_lay = QVBoxLayout(view_box)
        add_view_buttons(view_lay, [self.intensity_plot, self.envelope_plot, self.fft_plot])
        ctrl_layout.addWidget(view_box)

        # derived quantities
        info_box = QGroupBox("Derived Quantities")
        info_lay = QVBoxLayout(info_box)
        self.lbl_alpha = QLabel("alpha = ?")
        self.lbl_fringe = QLabel("\u0394x = ?")
        self.lbl_fringe_approx = QLabel("\u0394x (small \u03b1) = ?")
        self.lbl_k0 = QLabel("k_0 = ?")
        info_lay.addWidget(self.lbl_alpha)
        info_lay.addWidget(self.lbl_fringe)
        info_lay.addWidget(self.lbl_fringe_approx)
        info_lay.addWidget(self.lbl_k0)

        note = QLabel("k_0 = 2\u03c0 / \u03bb\n"
                       "\u0394x = \u03bb / (2\u00b7sin(\u03b1))\n"
                       "\u0394x \u2248 \u03bb / (2\u03b1)  [small \u03b1]\n"
                       "\u03b1 = 2\u00b7arctan(d / (2l))")
        note.setStyleSheet("color: #999; font-size: 11px;")
        note.setWordWrap(True)
        info_lay.addWidget(note)
        ctrl_layout.addWidget(info_box)

        ctrl_layout.addStretch()
        layout.addWidget(make_scroll_ctrl(ctrl_layout))

        # connect
        for sl in [self.sl_wavelength, self.sl_arm, self.sl_sep,
                    self.sl_epsilon, self.sl_xrange]:
            sl.changed.connect(self._update)
        self.cb_I_log.stateChanged.connect(self._update)
        self.cb_fft_log.stateChanged.connect(self._update)
        self.cb_fft_xlog.stateChanged.connect(self._update)
        self._update()

    def _update(self):
        lam = self.sl_wavelength.value() * 1e-9
        l = self.sl_arm.value() * 1e-2
        d = self.sl_sep.value() * 1e-3
        eps_i = self.sl_epsilon.value()
        x_range = self.sl_xrange.value() * 1e-6
        n = 4096

        k0 = wavevector(lam)
        alpha = interference_angle(l, d)
        x = build_x_axis(x_range, n)

        I = intensity_profile(x, eps_i, k0, alpha)
        env = electric_field_envelope(x, eps_i, k0, alpha)
        freqs, mags = compute_fft(x, I)

        self.curve_I.setData(x, I)
        self.intensity_plot.setLogMode(x=False, y=self.cb_I_log.isChecked())
        self.curve_env.setData(x, env)
        self.curve_fft.setData(freqs, mags)
        self.fft_plot.setLogMode(x=self.cb_fft_xlog.isChecked(),
                                  y=self.cb_fft_log.isChecked())

        alpha_deg = np.degrees(alpha)
        self.lbl_alpha.setText(f"alpha = {alpha_deg:.4f} deg  ({alpha:.6f} rad)")
        self.lbl_k0.setText(f"k_0 = {k0:.2e} 1/m")
        if alpha > 1e-8:
            dx = fringe_spacing(lam, alpha)
            dx_approx = lam / (2 * alpha)
            self.lbl_fringe.setText(f"\u0394x = {dx*1e6:.3f} \u03bcm")
            self.lbl_fringe_approx.setText(f"\u0394x (small \u03b1) \u2248 {dx_approx*1e6:.3f} \u03bcm")
        else:
            self.lbl_fringe.setText("\u0394x = \u221e")
            self.lbl_fringe_approx.setText("\u0394x (small \u03b1) = \u221e")

        self.alpha_changed.emit(alpha_deg)


# ─── main window ────────────────────────────────────────────────

class TheoreticalModelWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mach-Zehnder Interferometer -- Theoretical Model")
        self.resize(1500, 950)
        pg.setConfigOptions(antialias=True)

        tabs = QTabWidget()

        self.sup_tab = SuperpositionTab()
        self.mz_tab = MZGeometryTab()

        # link alpha: MZ geometry -> superposition
        self.mz_tab.alpha_changed.connect(self.sup_tab.receive_alpha)

        tabs.addTab(self.sup_tab, "Wave Superposition")
        tabs.addTab(self.mz_tab, "MZ Interferometer Geometry")
        self.setCentralWidget(tabs)

        # trigger initial alpha push
        self.mz_tab._update()


# ─── standalone entry ───────────────────────────────────────────

def run():
    app = QApplication.instance() or QApplication(sys.argv)
    win = TheoreticalModelWindow()
    win.show()
    if not QApplication.instance().property("running"):
        app.setProperty("running", True)
        sys.exit(app.exec_())
    return win


if __name__ == '__main__':
    run()
