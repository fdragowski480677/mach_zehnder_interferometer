"""
Mach-Zehnder interferometer — oscilloscope (time-animated wave viewer).
Shows E_a(x,t), E_b(x,t), E_total(x,t), I(x,t) evolving in real time.
Also shows static (frozen) plots: E(x), I(x), FFT of E_total, FFT of I.
Includes animated MZ system diagram.
"""

import sys
import time as _time
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QPushButton, QSpinBox,
    QFormLayout, QScrollArea, QSplitter
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QColor, QFont, QBrush, QPainterPath

from physics import (
    wavevector, beam_amplitudes, compute_fft, fringe_spacing,
    fringe_frequency, find_fringe_peaks, superposition_field,
    field_a_time, field_b_time, superposition_time, build_x_axis
)


# reuse ParamControl from theoretical_model
from theoretical_model import ParamControl, make_scroll_ctrl


# ─── MZ interferometer animated diagram ─────────────────────────

class MZDiagramWidget(QWidget):
    """
    Animated schematic of the Mach-Zehnder interferometer.
    Corrected layout:
      L + collimator -> C_in (polarizer, 45deg) -> P1 (beam splitter)
        Arm A: C_a (polarizer) -> Z_a (mirror) -> P2 (recombination)
        Arm B: C_b (polarizer) -> Z_b (mirror) -> P2 (recombination)
      P2 -> interfering beams -> C_out (polarizer) -> Camera
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(500, 320)
        self.setMaximumHeight(340)
        self._active = False
        self._beam_phase = 0.0

        self._timer = QTimer()
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30fps for diagram animation

    def set_active(self, active):
        self._active = active
        self.update()

    def _tick(self):
        if self._active:
            self._beam_phase += 0.15
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        # background
        p.fillRect(0, 0, w, h, QColor(30, 30, 40))

        # coordinate helpers
        cx, cy = w // 2, h // 2
        arm_w = int(w * 0.28)
        arm_h = int(h * 0.30)
        comp_r = 8

        # key positions
        laser_x = cx - arm_w - 100
        col_x = laser_x + 40
        cin_x = cx - arm_w - 20
        p1_x = cx - arm_w + 20
        p1_y = cy

        ca_x, ca_y = p1_x, cy - arm_h       # polarizer A (top, on arm A)
        cb_x, cb_y = p1_x, cy + arm_h       # polarizer B (bottom, on arm B)
        za_x, za_y = cx + arm_w - 20, cy - arm_h  # mirror A
        zb_x, zb_y = cx + arm_w - 20, cy + arm_h  # mirror B

        p2_x, p2_y = cx + arm_w + 40, cy  # recombination BS
        cout_x = p2_x + 50
        cam_x = p2_x + 100

        label_font = QFont("Segoe UI", 9)
        p.setFont(label_font)

        def draw_component(x, y, label, color, shape='rect'):
            p.setPen(QPen(QColor(*color), 2))
            p.setBrush(QBrush(QColor(*color, 60)))
            if shape == 'rect':
                p.drawRect(x - comp_r, y - comp_r, comp_r * 2, comp_r * 2)
            elif shape == 'diamond':
                path = QPainterPath()
                path.moveTo(x, y - comp_r - 2)
                path.lineTo(x + comp_r + 2, y)
                path.lineTo(x, y + comp_r + 2)
                path.lineTo(x - comp_r - 2, y)
                path.closeSubpath()
                p.drawPath(path)
            elif shape == 'circle':
                p.drawEllipse(x - comp_r, y - comp_r, comp_r * 2, comp_r * 2)
            p.setPen(QPen(QColor(220, 220, 220)))
            p.drawText(x - 20, y + comp_r + 15, 40, 16, Qt.AlignCenter, label)

        # laser
        p.setPen(QPen(QColor(200, 50, 50), 2))
        p.setBrush(QBrush(QColor(200, 50, 50, 80)))
        p.drawRect(laser_x - 15, cy - 8, 30, 16)
        p.setPen(QPen(QColor(220, 220, 220)))
        p.drawText(laser_x - 15, cy - 22, 30, 16, Qt.AlignCenter, "L")

        # collimator
        p.setPen(QPen(QColor(150, 150, 200), 2))
        p.drawRect(col_x - 4, cy - 10, 8, 20)
        p.drawText(col_x - 15, cy - 22, 30, 16, Qt.AlignCenter, "Col")

        # components
        draw_component(cin_x, cy, "C_in", (100, 200, 100), 'rect')
        draw_component(p1_x, cy, "P1", (200, 200, 100), 'diamond')
        draw_component(ca_x, ca_y, "C_a", (100, 200, 100), 'rect')
        draw_component(cb_x, cb_y, "C_b", (100, 200, 100), 'rect')
        draw_component(za_x, za_y, "Z_a", (150, 150, 255), 'rect')
        draw_component(zb_x, zb_y, "Z_b", (150, 150, 255), 'rect')
        draw_component(p2_x, p2_y, "P2", (200, 200, 100), 'diamond')
        draw_component(cout_x, cy, "C_out", (100, 200, 100), 'rect')

        # camera
        p.setPen(QPen(QColor(200, 100, 255), 2))
        p.setBrush(QBrush(QColor(200, 100, 255, 60)))
        p.drawRect(cam_x - 12, cy - 10, 24, 20)
        p.setPen(QPen(QColor(220, 220, 220)))
        p.drawText(cam_x - 20, cy + 14, 40, 16, Qt.AlignCenter, "Cam")

        # beam paths (static lines)
        path_pen = QPen(QColor(80, 80, 80), 1, Qt.DashLine)
        p.setPen(path_pen)
        # main: laser -> C_in -> P1
        p.drawLine(laser_x + 15, cy, p1_x - comp_r, cy)
        # arm A: P1 up -> C_a -> right -> Z_a -> down -> P2
        p.drawLine(p1_x, cy - comp_r, p1_x, ca_y)
        p.drawLine(ca_x + comp_r, ca_y, za_x - comp_r, za_y)
        p.drawLine(za_x, za_y + comp_r, za_x, p2_y)
        p.drawLine(za_x, p2_y, p2_x - comp_r, p2_y)
        # arm B: P1 down -> C_b -> right -> Z_b -> up -> P2
        p.drawLine(p1_x, cy + comp_r, p1_x, cb_y)
        p.drawLine(cb_x + comp_r, cb_y, zb_x - comp_r, zb_y)
        p.drawLine(zb_x, zb_y - comp_r, zb_x, p2_y)
        # P2 -> C_out -> Camera
        p.drawLine(p2_x + comp_r, cy, cam_x - 12, cy)

        # animated beam
        if self._active:
            import math
            phase = self._beam_phase
            beam_color_a = QColor(255, 80, 80)
            beam_color_b = QColor(80, 150, 255)
            beam_color_out = QColor(255, 200, 80)

            def draw_beam_segment(x1, y1, x2, y2, color, ph_offset=0):
                length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                if length < 1:
                    return
                dot_spacing = 12
                n_dots = int(length / dot_spacing)
                for i in range(n_dots + 1):
                    t_param = ((i * dot_spacing + (phase + ph_offset) * dot_spacing) % length) / length
                    dx = x1 + t_param * (x2 - x1)
                    dy = y1 + t_param * (y2 - y1)
                    brightness = int(128 + 127 * math.sin(t_param * 6.28 + phase + ph_offset))
                    c = QColor(color)
                    c.setAlpha(max(40, brightness))
                    p.setPen(QPen(c, 3))
                    p.drawPoint(int(dx), int(dy))

            # main beam: laser -> P1
            draw_beam_segment(laser_x + 15, cy, p1_x - comp_r, cy, beam_color_a)
            # arm A
            draw_beam_segment(p1_x, cy - comp_r, p1_x, ca_y, beam_color_a, 0.5)
            draw_beam_segment(ca_x + comp_r, ca_y, za_x - comp_r, za_y, beam_color_a, 1.0)
            draw_beam_segment(za_x, za_y + comp_r, za_x, p2_y, beam_color_a, 1.5)
            draw_beam_segment(za_x, p2_y, p2_x - comp_r, p2_y, beam_color_a, 2.0)
            # arm B
            draw_beam_segment(p1_x, cy + comp_r, p1_x, cb_y, beam_color_b, 0.3)
            draw_beam_segment(cb_x + comp_r, cb_y, zb_x - comp_r, zb_y, beam_color_b, 0.8)
            draw_beam_segment(zb_x, zb_y - comp_r, zb_x, p2_y, beam_color_b, 1.3)
            # output: P2 -> Camera
            draw_beam_segment(p2_x + comp_r, cy, cam_x - 12, cy, beam_color_out, 2.5)

        p.end()


# ─── Oscilloscope Tab ───────────────────────────────────────────

class OscilloscopeTab(QWidget):
    """
    Time-animated E(x,t) viewer + static frozen plots + animated MZ diagram.
    """

    def __init__(self):
        super().__init__()
        self._t = 0.0
        self._playing = False
        self._speed = 1.0
        self._last_real_time = None
        self._mz_alpha_deg = 5.0

        layout = QHBoxLayout(self)

        # ── left: plots (scrollable) ──
        # time-dependent
        self.time_field_plot = pg.PlotWidget(title="E(x,t) -- time-evolving")
        self.time_field_plot.setLabel('bottom', 'Position x', units='m')
        self.time_field_plot.setLabel('left', 'E', units='arb.')
        self.time_field_plot.showGrid(x=True, y=True, alpha=0.3)
        self.time_field_plot.addLegend(offset=(10, 10))
        self.t_curve_ea = self.time_field_plot.plot(pen=pg.mkPen('#5599FF', width=1), name='E_a')
        self.t_curve_eb = self.time_field_plot.plot(pen=pg.mkPen('#FF9955', width=1), name='E_b')
        self.t_curve_et = self.time_field_plot.plot(pen=pg.mkPen('#FFFFFF', width=2), name='E_total')

        self.time_I_plot = pg.PlotWidget(title="I(x,t) -- time-evolving intensity")
        self.time_I_plot.setLabel('bottom', 'Position x', units='m')
        self.time_I_plot.setLabel('left', 'Intensity', units='arb.')
        self.time_I_plot.showGrid(x=True, y=True, alpha=0.3)
        self.t_curve_I = self.time_I_plot.plot(pen=pg.mkPen('#FF6B6B', width=2))

        # static frozen
        self.static_field_plot = pg.PlotWidget(title="E(x) -- frozen (time-averaged envelope)")
        self.static_field_plot.setLabel('bottom', 'Position x', units='m')
        self.static_field_plot.setLabel('left', 'E', units='arb.')
        self.static_field_plot.showGrid(x=True, y=True, alpha=0.3)
        self.static_field_plot.addLegend(offset=(10, 10))
        self.s_curve_ea = self.static_field_plot.plot(pen=pg.mkPen('#5599FF', width=1), name='E_a')
        self.s_curve_eb = self.static_field_plot.plot(pen=pg.mkPen('#FF9955', width=1), name='E_b')
        self.s_curve_et = self.static_field_plot.plot(pen=pg.mkPen('#FFFFFF', width=2), name='E_total')

        self.static_I_plot = pg.PlotWidget(title="I(x) -- frozen intensity")
        self.static_I_plot.setLabel('bottom', 'Position x', units='m')
        self.static_I_plot.setLabel('left', 'Intensity', units='arb.')
        self.static_I_plot.showGrid(x=True, y=True, alpha=0.3)
        self.s_curve_I = self.static_I_plot.plot(pen=pg.mkPen('#FF6B6B', width=2))

        # FFT of E_total (DC removed)
        self.fft_E_plot = pg.PlotWidget(title="FFT of E_total (DC removed)")
        self.fft_E_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_E_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_E_plot.showGrid(x=True, y=True, alpha=0.3)
        self.fft_E_curve = self.fft_E_plot.plot(pen=pg.mkPen('#55CCFF', width=2))
        self.fft_E_peaks = self.fft_E_plot.plot(pen=None, symbol='o',
                                                  symbolPen='r', symbolBrush='r', symbolSize=8)
        self.fft_E_theory_line = pg.InfiniteLine(angle=90, pen=pg.mkPen('g', width=1, style=Qt.DashLine))
        self.fft_E_plot.addItem(self.fft_E_theory_line)

        # FFT of Intensity (DC removed)
        self.fft_I_plot = pg.PlotWidget(title="FFT of Intensity (DC removed)")
        self.fft_I_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_I_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_I_plot.showGrid(x=True, y=True, alpha=0.3)
        self.fft_I_curve = self.fft_I_plot.plot(pen=pg.mkPen('#FFE66D', width=2))
        self.fft_I_peaks = self.fft_I_plot.plot(pen=None, symbol='o',
                                                  symbolPen='r', symbolBrush='r', symbolSize=8)
        self.fft_I_theory_line = pg.InfiniteLine(angle=90, pen=pg.mkPen('g', width=1, style=Qt.DashLine))
        self.fft_I_plot.addItem(self.fft_I_theory_line)

        # MZ diagram
        self.diagram = MZDiagramWidget()

        # assemble scrollable plot area
        all_plots = [self.time_field_plot, self.time_I_plot,
                     self.static_field_plot, self.static_I_plot,
                     self.fft_E_plot, self.fft_I_plot]
        plots_inner = QWidget()
        plots_lay = QVBoxLayout(plots_inner)
        plots_lay.setContentsMargins(0, 0, 0, 0)
        plots_lay.setSpacing(4)
        plot_h = 260
        for pl in all_plots:
            pl.setMinimumHeight(plot_h)
            pl.setMaximumHeight(plot_h)
            plots_lay.addWidget(pl)
        self.diagram.setMinimumHeight(320)
        self.diagram.setMaximumHeight(340)
        plots_lay.addWidget(self.diagram)
        plots_inner.setMinimumHeight(plot_h * len(all_plots) + 340 + 4 * (len(all_plots) + 1))
        plot_scroll = QScrollArea()
        plot_scroll.setWidget(plots_inner)
        plot_scroll.setWidgetResizable(True)
        layout.addWidget(plot_scroll, stretch=3)

        # ── right: controls ──
        ctrl_layout = QVBoxLayout()
        ctrl_layout.setAlignment(Qt.AlignTop)

        # playback
        play_box = QGroupBox("Playback")
        play_lay = QVBoxLayout(play_box)

        btn_row = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setStyleSheet("padding: 8px; font-weight: bold;")
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)
        self.btn_reset = QPushButton("Reset")
        btn_row.addWidget(self.btn_play)
        btn_row.addWidget(self.btn_pause)
        btn_row.addWidget(self.btn_reset)
        play_lay.addLayout(btn_row)

        fps_row = QFormLayout()
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 160)
        self.spin_fps.setValue(30)
        self.spin_fps.setSuffix(" fps")
        fps_row.addRow("Frame rate:", self.spin_fps)

        self.sl_speed = ParamControl("Speed", "x", 0.01, 10.0, 1.0, decimals=2)
        play_lay.addLayout(fps_row)
        play_lay.addWidget(self.sl_speed)

        self.lbl_time = QLabel("t = 0.000 fs")
        play_lay.addWidget(self.lbl_time)
        ctrl_layout.addWidget(play_box)

        # params
        params_box = QGroupBox("Parameters")
        params_lay = QVBoxLayout(params_box)
        self.sl_wavelength = ParamControl("lambda", "nm", 400, 800, 633, decimals=1)
        self.sl_alpha = ParamControl("alpha", "deg", 0.001, 30.0, 5.0, decimals=3)
        self.sl_eps0 = ParamControl("E_0", "arb.", 0.1, 5.0, 1.0, decimals=3)
        self.sl_theta_init = ParamControl("theta_in", "deg", 0, 180, 45, decimals=1)
        self.sl_theta_a = ParamControl("theta_C_a", "deg", 0, 180, 0, decimals=1)
        self.sl_theta_b = ParamControl("theta_C_b", "deg", 0, 180, 90, decimals=1)
        self.sl_theta_final = ParamControl("theta_out", "deg", 0, 180, 45, decimals=1)
        self.sl_xrange = ParamControl("x range", "um", 1, 200, 20, decimals=1)
        for sl in [self.sl_wavelength, self.sl_alpha, self.sl_eps0,
                    self.sl_theta_init, self.sl_theta_a, self.sl_theta_b,
                    self.sl_theta_final, self.sl_xrange]:
            params_lay.addWidget(sl)
        ctrl_layout.addWidget(params_box)

        # peak info
        peak_box = QGroupBox("FFT Peak Detection")
        peak_lay = QVBoxLayout(peak_box)
        self.lbl_theory_freq = QLabel("f_theory = ?")
        self.lbl_detected_freq = QLabel("f_detected = ?")
        self.lbl_freq_error = QLabel("error = ?")
        peak_lay.addWidget(self.lbl_theory_freq)
        peak_lay.addWidget(self.lbl_detected_freq)
        peak_lay.addWidget(self.lbl_freq_error)
        ctrl_layout.addWidget(peak_box)

        ctrl_layout.addStretch()
        layout.addWidget(make_scroll_ctrl(ctrl_layout))

        # timer
        self._anim_timer = QTimer()
        self._anim_timer.timeout.connect(self._tick)

        # signals
        self.btn_play.clicked.connect(self._play)
        self.btn_pause.clicked.connect(self._pause)
        self.btn_reset.clicked.connect(self._reset)
        self.spin_fps.valueChanged.connect(self._fps_changed)
        for sl in [self.sl_wavelength, self.sl_alpha, self.sl_eps0,
                    self.sl_theta_init, self.sl_theta_a, self.sl_theta_b,
                    self.sl_theta_final, self.sl_xrange]:
            sl.changed.connect(self._update_static)
        self.sl_speed.changed.connect(lambda: setattr(self, '_speed', self.sl_speed.value()))

        pg.setConfigOptions(antialias=True)
        self._update_static()

    def receive_alpha(self, alpha_deg):
        self._mz_alpha_deg = alpha_deg
        self.sl_alpha.set_value(alpha_deg)
        self._update_static()

    def _play(self):
        self._playing = True
        self._last_real_time = _time.perf_counter()
        interval = max(1, int(1000 / self.spin_fps.value()))
        self._anim_timer.start(interval)
        self.btn_play.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.diagram.set_active(True)

    def _pause(self):
        self._playing = False
        self._anim_timer.stop()
        self.btn_play.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.diagram.set_active(False)

    def _reset(self):
        self._pause()
        self._t = 0.0
        self.lbl_time.setText("t = 0.000 fs")
        self._update_time_plots()

    def _fps_changed(self, fps):
        if self._anim_timer.isActive():
            self._anim_timer.setInterval(max(1, int(1000 / fps)))

    def _get_params(self):
        lam = self.sl_wavelength.value() * 1e-9
        alpha = np.radians(self.sl_alpha.value())
        eps0 = self.sl_eps0.value()
        th_in = np.radians(self.sl_theta_init.value())
        th_a = np.radians(self.sl_theta_a.value())
        th_b = np.radians(self.sl_theta_b.value())
        th_out = np.radians(self.sl_theta_final.value())
        x_range = self.sl_xrange.value() * 1e-6
        k0 = wavevector(lam)
        eps_a, eps_b = beam_amplitudes(eps0, th_in, th_a, th_b, th_out)
        c = 3e8
        omega = 2 * np.pi * c / lam
        x = build_x_axis(x_range, 4096)
        return lam, alpha, k0, eps_a, eps_b, omega, x

    def _tick(self):
        now = _time.perf_counter()
        if self._last_real_time is not None:
            dt_real = now - self._last_real_time
            self._t += dt_real * self._speed
        self._last_real_time = now
        self._update_time_plots()

    def _update_time_plots(self):
        lam, alpha, k0, eps_a, eps_b, omega, x = self._get_params()

        ea = field_a_time(x, self._t, eps_a, k0, alpha, omega)
        eb = field_b_time(x, self._t, eps_b, k0, alpha, omega)
        e_total, I = superposition_time(x, self._t, eps_a, eps_b, k0, alpha, omega)

        self.t_curve_ea.setData(x, ea)
        self.t_curve_eb.setData(x, eb)
        self.t_curve_et.setData(x, e_total)
        self.t_curve_I.setData(x, I)

        t_fs = self._t * 1e15
        if t_fs < 1000:
            self.lbl_time.setText(f"t = {t_fs:.3f} fs")
        else:
            self.lbl_time.setText(f"t = {t_fs:.1f} fs")

    def _update_static(self):
        lam, alpha, k0, eps_a, eps_b, omega, x = self._get_params()

        # static (t=0) fields
        ea0 = eps_a * np.cos(k0 * alpha * x)
        eb0 = eps_b * np.cos(-k0 * alpha * x)
        _, e0_real, I0 = superposition_field(x, eps_a, eps_b, k0, alpha)

        self.s_curve_ea.setData(x, ea0)
        self.s_curve_eb.setData(x, eb0)
        self.s_curve_et.setData(x, e0_real)
        self.s_curve_I.setData(x, I0)

        # FFT with DC removal + peak detection
        f_e, m_e = compute_fft(x, e0_real, remove_dc=True)
        self.fft_E_curve.setData(f_e, m_e)
        pk_f, pk_m = find_fringe_peaks(f_e, m_e)
        self.fft_E_peaks.setData(pk_f, pk_m)

        f_I, m_I = compute_fft(x, I0, remove_dc=True)
        self.fft_I_curve.setData(f_I, m_I)
        pk_fI, pk_mI = find_fringe_peaks(f_I, m_I)
        self.fft_I_peaks.setData(pk_fI, pk_mI)

        # theoretical fringe frequency
        f_th = fringe_frequency(lam, alpha) if alpha > 1e-8 else 0
        self.fft_E_theory_line.setValue(f_th)
        self.fft_I_theory_line.setValue(f_th)

        self.lbl_theory_freq.setText(f"f_theory = {f_th:.2e} 1/m")
        if len(pk_fI) > 0:
            best = pk_fI[np.argmax(pk_mI)]
            self.lbl_detected_freq.setText(f"f_detected = {best:.2e} 1/m")
            if f_th > 0:
                err = abs(best - f_th) / f_th * 100
                self.lbl_freq_error.setText(f"error = {err:.2f}%")
            else:
                self.lbl_freq_error.setText("error = --")
        else:
            self.lbl_detected_freq.setText("f_detected = -- (no peak)")
            self.lbl_freq_error.setText("error = --")

        self._update_time_plots()
