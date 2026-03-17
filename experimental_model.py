"""
Mach-Zehnder interferometer — experimental data acquisition model.
Two measurement modes:
  Tab 1: Snapshot (N photos) — capture N frames, save as BMP, analyze fringes
  Tab 2: Continuous Recording — record over time, time-series analysis
Common: live preview, camera controls, comparison trigger.

Run standalone: python experimental_model.py
"""

import sys
import os
import time
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QPushButton, QSpinBox, QDoubleSpinBox,
    QFormLayout, QSplitter, QMessageBox, QFileDialog,
    QTabWidget, QScrollArea, QTextEdit, QLineEdit, QProgressBar
)
from PyQt5.QtCore import Qt, QTimer

from camera_interface import SimulatedCamera, BaslerCamera
from fringe_analysis import (
    extract_profile, analyze_frame_set,
    analyze_time_series, allan_variance, fft_fringe_frequency
)


# ─── Camera Controls Panel ──────────────────────────────────────

class CameraControlsPanel(QGroupBox):
    """Shared camera connection and settings controls."""

    def __init__(self, parent_window):
        super().__init__("Camera")
        self.parent_window = parent_window
        layout = QFormLayout(self)

        self.edit_ip = QLineEdit("172.29.1.51")
        self.edit_ip.setPlaceholderText("IP or leave empty for first camera")
        layout.addRow("Camera IP:", self.edit_ip)

        self.spin_exposure = QSpinBox()
        self.spin_exposure.setRange(10, 1000000)
        self.spin_exposure.setValue(5000)
        self.spin_exposure.setSuffix(" us")
        layout.addRow("Exposure:", self.spin_exposure)

        self.spin_pixel = QDoubleSpinBox()
        self.spin_pixel.setRange(0.1, 100.0)
        self.spin_pixel.setValue(3.45)
        self.spin_pixel.setSuffix(" um")
        self.spin_pixel.setDecimals(2)
        layout.addRow("Pixel size:", self.spin_pixel)

        btn_row = QHBoxLayout()
        self.btn_connect = QPushButton("Connect Basler")
        self.btn_simulated = QPushButton("Use Simulated")
        self.btn_simulated.setStyleSheet("color: #888;")
        btn_row.addWidget(self.btn_connect)
        btn_row.addWidget(self.btn_simulated)
        layout.addRow(btn_row)

        self.lbl_status = QLabel("Disconnected")
        layout.addRow("Status:", self.lbl_status)

        self.btn_connect.clicked.connect(self._connect_basler)
        self.btn_simulated.clicked.connect(self._use_simulated)

    def _connect_basler(self):
        ip = self.edit_ip.text().strip() or None
        px = self.spin_pixel.value() * 1e-6
        exp = self.spin_exposure.value()
        try:
            cam = BaslerCamera(ip_address=ip, pixel_size=px, exposure_us=exp)
            cam.connect()
            self.parent_window._switch_camera(cam)
            self.lbl_status.setText(f"Connected: {ip or 'auto'}")
            self.lbl_status.setStyleSheet("color: #4CAF50;")
        except Exception as e:
            QMessageBox.warning(self, "Connection Failed", str(e))
            self.lbl_status.setText(f"Failed: {e}")
            self.lbl_status.setStyleSheet("color: #F44336;")

    def _use_simulated(self):
        cam = SimulatedCamera()
        cam.connect()
        self.parent_window._switch_camera(cam)
        self.lbl_status.setText("Simulated camera")
        self.lbl_status.setStyleSheet("color: #FF9800;")


# ─── Tab 1: Snapshot Mode (N photos) ────────────────────────────

class SnapshotTab(QWidget):
    """Capture N frames, save as BMP, analyze fringe spacing."""

    def __init__(self, parent_window):
        super().__init__()
        self.parent_window = parent_window
        self._frames = []
        self._results = None

        layout = QHBoxLayout(self)

        # plots
        splitter = QSplitter(Qt.Vertical)

        self.avg_plot = pg.PlotWidget(title="Averaged Intensity Profile")
        self.avg_plot.setLabel('bottom', 'Position x', units='m')
        self.avg_plot.setLabel('left', 'Intensity')
        self.avg_plot.showGrid(x=True, y=True, alpha=0.3)
        self.avg_curve = self.avg_plot.plot(pen=pg.mkPen('#4ECDC4', width=2))
        self.peak_dots = self.avg_plot.plot(pen=None, symbol='o',
                                             symbolPen='r', symbolBrush='r', symbolSize=6)

        self.fft_plot = pg.PlotWidget(title="FFT of Averaged Intensity (DC removed)")
        self.fft_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_plot.setLabel('left', 'Magnitude')
        self.fft_plot.showGrid(x=True, y=True, alpha=0.3)
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen('#FFE66D', width=2))
        self.fft_peaks = self.fft_plot.plot(pen=None, symbol='o',
                                              symbolPen='r', symbolBrush='r', symbolSize=8)

        self.hist_plot = pg.PlotWidget(title="Fringe Spacing Histogram")
        self.hist_plot.setLabel('bottom', 'Fringe spacing', units='m')
        self.hist_plot.setLabel('left', 'Count')
        self.hist_plot.showGrid(x=True, y=True, alpha=0.3)

        splitter.addWidget(self.avg_plot)
        splitter.addWidget(self.fft_plot)
        splitter.addWidget(self.hist_plot)
        layout.addWidget(splitter, stretch=3)

        # controls
        ctrl = QWidget()
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setAlignment(Qt.AlignTop)

        cap_box = QGroupBox("Capture")
        cap_lay = QFormLayout(cap_box)
        self.spin_n = QSpinBox()
        self.spin_n.setRange(1, 10000)
        self.spin_n.setValue(10)
        cap_lay.addRow("N frames:", self.spin_n)

        self.btn_capture = QPushButton("Capture N Frames")
        self.btn_capture.setStyleSheet("padding: 8px; font-weight: bold;")
        cap_lay.addRow(self.btn_capture)

        self.progress = QProgressBar()
        self.progress.setMaximum(100)
        cap_lay.addRow(self.progress)

        self.btn_save_bmp = QPushButton("Save Frames as BMP")
        self.btn_save_bmp.setEnabled(False)
        cap_lay.addRow(self.btn_save_bmp)

        self.btn_save_csv = QPushButton("Save Analysis CSV")
        self.btn_save_csv.setEnabled(False)
        cap_lay.addRow(self.btn_save_csv)
        ctrl_layout.addWidget(cap_box)

        # results
        res_box = QGroupBox("Analysis Results")
        res_lay = QVBoxLayout(res_box)
        self.txt_results = QTextEdit()
        self.txt_results.setReadOnly(True)
        self.txt_results.setMaximumHeight(300)
        self.txt_results.setStyleSheet("font-family: monospace; font-size: 11px;")
        res_lay.addWidget(self.txt_results)
        ctrl_layout.addWidget(res_box)

        ctrl_layout.addStretch()
        layout.addWidget(ctrl, stretch=1)

        # signals
        self.btn_capture.clicked.connect(self._capture)
        self.btn_save_bmp.clicked.connect(self._save_bmps)
        self.btn_save_csv.clicked.connect(self._save_csv)

    def _capture(self):
        cam = self.parent_window.camera
        n = self.spin_n.value()
        self._frames = []
        self.progress.setValue(0)
        self.txt_results.clear()

        for i in range(n):
            try:
                frame = cam.get_raw_frame()
                self._frames.append(frame)
            except Exception as e:
                self.txt_results.append(f"Error on frame {i}: {e}")
                break
            self.progress.setValue(int((i + 1) / n * 100))
            QApplication.processEvents()

        if len(self._frames) == 0:
            self.txt_results.append("No frames captured.")
            return

        x = cam.get_pixel_positions()
        self._x = x

        # analyze
        self._results = analyze_frame_set(self._frames, x)
        self._display_results(x)
        self.btn_save_bmp.setEnabled(True)
        self.btn_save_csv.setEnabled(True)

    def _display_results(self, x):
        stats = self._results

        # averaged profile
        profiles = [extract_profile(f) for f in self._frames]
        avg = np.mean(profiles, axis=0)
        self.avg_curve.setData(x, avg)

        # show peaks on averaged profile
        from fringe_analysis import find_fringe_positions
        pk_x, pk_I, _ = find_fringe_positions(x, avg)
        self.peak_dots.setData(pk_x, pk_I)

        # FFT
        fft_res = fft_fringe_frequency(x, avg)
        self.fft_curve.setData(fft_res['freqs'], fft_res['magnitudes'])
        self.fft_peaks.setData(fft_res['all_peak_freqs'], fft_res['all_peak_mags'])

        # histogram of fringe spacings
        if stats['dx'] is not None and stats['dx']['n'] > 0:
            all_spacings = []
            for r in stats['per_frame']:
                all_spacings.extend(r['spacings'].tolist())
            if all_spacings:
                y, bin_edges = np.histogram(all_spacings, bins='auto')
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                self.hist_plot.clear()
                self.hist_plot.plot(bin_centers, y, stepMode=False,
                                    fillLevel=0, brush=(78, 205, 196, 80),
                                    pen=pg.mkPen('#4ECDC4', width=2))

        # text results
        txt = f"Captured {stats['n_frames']} frames\n"
        txt += f"Detected peaks (avg): {np.mean([r['n_peaks'] for r in stats['per_frame']]):.1f}\n\n"

        if stats['dx']:
            d = stats['dx']
            txt += f"--- Fringe Spacing ---\n"
            txt += f"  Mean Dx = {d['mean']*1e6:.3f} um\n"
            txt += f"  Std     = {d['std']*1e6:.3f} um\n"
            txt += f"  SEM     = {d['sem']*1e6:.4f} um\n"
            if not np.isnan(d['ci95']):
                txt += f"  95% CI  = +/- {d['ci95']*1e6:.4f} um\n"
            txt += f"  N       = {d['n']}\n\n"

        if stats['fft_freq']:
            f = stats['fft_freq']
            txt += f"--- FFT Frequency ---\n"
            txt += f"  Mean f  = {f['mean']:.2e} 1/m\n"
            txt += f"  Std     = {f['std']:.2e} 1/m\n"
            txt += f"  => Dx   = {1/f['mean']*1e6:.3f} um (from FFT)\n\n"

        if stats['visibility']:
            v = stats['visibility']
            txt += f"--- Fringe Visibility ---\n"
            txt += f"  Mean V  = {v['mean']:.4f}\n"
            txt += f"  Std     = {v['std']:.4f}\n"

        self.txt_results.setText(txt)

    def _save_bmps(self):
        if not self._frames:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select folder for BMP files")
        if not folder:
            return
        for i, frame in enumerate(self._frames):
            from PIL import Image
            img = Image.fromarray(frame.astype(np.uint16) if frame.max() > 255 else frame.astype(np.uint8))
            img.save(os.path.join(folder, f"frame_{i:04d}.bmp"))
        self.parent_window.statusBar().showMessage(f"Saved {len(self._frames)} BMPs to {folder}")

    def _save_csv(self):
        if self._results is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save analysis", "", "CSV (*.csv)")
        if not path:
            return
        # save per-frame summaries
        with open(path, 'w') as f:
            f.write("frame,n_peaks,dx_mean_m,dx_std_m,fft_freq,visibility\n")
            for i, r in enumerate(self._results['per_frame']):
                f.write(f"{i},{r['n_peaks']},{r['mean']:.10e},{r['std']:.10e},"
                        f"{r['fft_peak_freq']:.10e},{r['visibility']:.6f}\n")
        self.parent_window.statusBar().showMessage(f"Saved analysis to {path}")


# ─── Tab 2: Continuous Recording ────────────────────────────────

class ContinuousTab(QWidget):
    """Record continuously, analyze Δx(t) over time."""

    def __init__(self, parent_window):
        super().__init__()
        self.parent_window = parent_window
        self._recording = False
        self._frames = []
        self._timestamps = []
        self._results = None

        layout = QHBoxLayout(self)

        # plots
        splitter = QSplitter(Qt.Vertical)

        self.dx_plot = pg.PlotWidget(title="Fringe Spacing vs Time")
        self.dx_plot.setLabel('bottom', 'Time', units='s')
        self.dx_plot.setLabel('left', 'Spacing', units='m')
        self.dx_plot.showGrid(x=True, y=True, alpha=0.3)
        self.dx_curve = self.dx_plot.plot(pen=pg.mkPen('#4ECDC4', width=2))

        self.vis_plot = pg.PlotWidget(title="Fringe Visibility vs Time")
        self.vis_plot.setLabel('bottom', 'Time', units='s')
        self.vis_plot.setLabel('left', 'Visibility')
        self.vis_plot.showGrid(x=True, y=True, alpha=0.3)
        self.vis_curve = self.vis_plot.plot(pen=pg.mkPen('#FFE66D', width=2))

        self.allan_plot = pg.PlotWidget(title="Allan Variance")
        self.allan_plot.setLabel('bottom', 'Averaging window (samples)')
        self.allan_plot.setLabel('left', 'Allan Variance')
        self.allan_plot.showGrid(x=True, y=True, alpha=0.3)
        self.allan_curve = self.allan_plot.plot(pen=pg.mkPen('#FF6B6B', width=2))

        splitter.addWidget(self.dx_plot)
        splitter.addWidget(self.vis_plot)
        splitter.addWidget(self.allan_plot)
        layout.addWidget(splitter, stretch=3)

        # controls
        ctrl = QWidget()
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setAlignment(Qt.AlignTop)

        rec_box = QGroupBox("Recording")
        rec_lay = QFormLayout(rec_box)

        self.spin_duration = QDoubleSpinBox()
        self.spin_duration.setRange(0.5, 600)
        self.spin_duration.setValue(10.0)
        self.spin_duration.setSuffix(" s")
        rec_lay.addRow("Duration:", self.spin_duration)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Start Recording")
        self.btn_start.setStyleSheet("padding: 8px; font-weight: bold;")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        rec_lay.addRow(btn_row)

        self.lbl_rec = QLabel("Idle")
        rec_lay.addRow("Status:", self.lbl_rec)

        self.btn_save = QPushButton("Save Time Series CSV")
        self.btn_save.setEnabled(False)
        rec_lay.addRow(self.btn_save)
        ctrl_layout.addWidget(rec_box)

        # results
        res_box = QGroupBox("Results")
        res_lay = QVBoxLayout(res_box)
        self.txt_results = QTextEdit()
        self.txt_results.setReadOnly(True)
        self.txt_results.setMaximumHeight(300)
        self.txt_results.setStyleSheet("font-family: monospace; font-size: 11px;")
        res_lay.addWidget(self.txt_results)
        ctrl_layout.addWidget(res_box)

        ctrl_layout.addStretch()
        layout.addWidget(ctrl, stretch=1)

        # signals
        self.btn_start.clicked.connect(self._start_rec)
        self.btn_stop.clicked.connect(self._stop_rec)
        self.btn_save.clicked.connect(self._save_csv)

        self._rec_timer = QTimer()
        self._rec_timer.timeout.connect(self._rec_tick)

    def _start_rec(self):
        self._frames = []
        self._timestamps = []
        self._recording = True
        self._rec_start = time.time()
        self._duration = self.spin_duration.value()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_save.setEnabled(False)
        self._rec_timer.start(33)  # ~30 fps
        self.lbl_rec.setText("Recording...")

    def _stop_rec(self):
        self._recording = False
        self._rec_timer.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_rec.setText(f"Done: {len(self._frames)} frames")

        if len(self._frames) > 0:
            self._analyze()

    def _rec_tick(self):
        elapsed = time.time() - self._rec_start
        try:
            frame = self.parent_window.camera.get_raw_frame()
            self._frames.append(frame)
            self._timestamps.append(elapsed)
            self.lbl_rec.setText(f"Recording... {elapsed:.1f} / {self._duration:.1f} s  "
                                 f"({len(self._frames)} frames)")
        except Exception as e:
            self.lbl_rec.setText(f"Error: {e}")

        if elapsed >= self._duration:
            self._stop_rec()

    def _analyze(self):
        x = self.parent_window.camera.get_pixel_positions()
        ts = np.array(self._timestamps)

        self._results = analyze_time_series(self._frames, ts, x)
        r = self._results

        # plot Δx(t)
        if len(r['dx_series']) > 0:
            self.dx_curve.setData(r['timestamps'][:len(r['dx_series'])], r['dx_series'])

        # plot visibility(t)
        if len(r['visibility_series']) > 0:
            t_vis = r['timestamps'][:len(r['visibility_series'])]
            self.vis_curve.setData(t_vis, r['visibility_series'])

        # Allan variance
        if len(r['dx_series']) > 3:
            taus, avars = allan_variance(r['dx_series'])
            if len(taus) > 0:
                self.allan_curve.setData(taus, avars)
                self.allan_plot.setLogMode(x=True, y=True)

        # text
        txt = f"Frames: {len(self._frames)}\n"
        txt += f"Duration: {ts[-1]:.2f} s\n"
        txt += f"Avg FPS: {len(self._frames)/ts[-1]:.1f}\n\n"

        if r['dx_stats'] and r['dx_stats']['n'] > 0:
            d = r['dx_stats']
            txt += f"--- Fringe Spacing ---\n"
            txt += f"  Mean Dx = {d['mean']*1e6:.3f} um\n"
            txt += f"  Std     = {d['std']*1e6:.3f} um\n"
            txt += f"  SEM     = {d['sem']*1e6:.4f} um\n"
            if not np.isnan(d['ci95']):
                txt += f"  95% CI  = +/- {d['ci95']*1e6:.4f} um\n\n"

        if r['vis_stats'] and r['vis_stats']['n'] > 0:
            v = r['vis_stats']
            txt += f"--- Visibility ---\n"
            txt += f"  Mean V  = {v['mean']:.4f}\n"
            txt += f"  Std     = {v['std']:.4f}\n"

        self.txt_results.setText(txt)
        self.btn_save.setEnabled(True)

    def _save_csv(self):
        if self._results is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save time series", "", "CSV (*.csv)")
        if not path:
            return
        r = self._results
        n = min(len(r['timestamps']), len(r['dx_series']))
        with open(path, 'w') as f:
            f.write("time_s,dx_m,visibility\n")
            for i in range(n):
                vis = r['visibility_series'][i] if i < len(r['visibility_series']) else float('nan')
                f.write(f"{r['timestamps'][i]:.6f},{r['dx_series'][i]:.10e},{vis:.6f}\n")
        self.parent_window.statusBar().showMessage(f"Saved to {path}")


# ─── Main Experimental Window ───────────────────────────────────

class ExperimentalModelWindow(QMainWindow):
    LIVE_FPS = 30

    def __init__(self, camera=None):
        super().__init__()
        self.setWindowTitle("Mach-Zehnder Interferometer -- Experimental Model")
        self.resize(1400, 900)

        self.camera = camera or SimulatedCamera()
        self.camera.connect()

        pg.setConfigOptions(antialias=True)
        self._build_ui()

        self._live_timer = QTimer()
        self._live_timer.timeout.connect(self._live_tick)
        self._live_timer.start(int(1000 / self.LIVE_FPS))

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # top: live preview + camera controls
        top = QHBoxLayout()

        self.live_plot = pg.PlotWidget(title="Live Camera Feed")
        self.live_plot.setLabel('bottom', 'Position x', units='m')
        self.live_plot.setLabel('left', 'Intensity')
        self.live_plot.showGrid(x=True, y=True, alpha=0.3)
        self.live_plot.setMaximumHeight(220)
        self.live_curve = self.live_plot.plot(pen=pg.mkPen('#FF6B6B', width=1.5))
        top.addWidget(self.live_plot, stretch=3)

        self.cam_panel = CameraControlsPanel(self)
        self.cam_panel.setMaximumWidth(400)
        top.addWidget(self.cam_panel)

        main_layout.addLayout(top)

        # bottom: measurement tabs
        tabs = QTabWidget()
        self.snapshot_tab = SnapshotTab(self)
        self.continuous_tab = ContinuousTab(self)
        tabs.addTab(self.snapshot_tab, "Snapshot (N Photos)")
        tabs.addTab(self.continuous_tab, "Continuous Recording")
        main_layout.addWidget(tabs)

        self.statusBar().showMessage("Ready -- using simulated camera")

    def _switch_camera(self, new_camera):
        """Switch to a different camera backend."""
        self._live_timer.stop()
        try:
            self.camera.disconnect()
        except Exception:
            pass
        self.camera = new_camera
        self._live_timer.start(int(1000 / self.LIVE_FPS))
        self.statusBar().showMessage("Camera switched")

    def _live_tick(self):
        try:
            frame = self.camera.get_frame()
            x = self.camera.get_pixel_positions()
            self.live_curve.setData(x, frame)
        except Exception:
            pass

    def closeEvent(self, event):
        self._live_timer.stop()
        try:
            self.camera.disconnect()
        except Exception:
            pass
        super().closeEvent(event)


# ─── standalone entry ───────────────────────────────────────────

def run():
    app = QApplication.instance() or QApplication(sys.argv)
    win = ExperimentalModelWindow()
    win.show()
    if not QApplication.instance().property("running"):
        app.setProperty("running", True)
        sys.exit(app.exec_())
    return win


if __name__ == '__main__':
    run()
