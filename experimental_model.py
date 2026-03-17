"""
Mach-Zehnder interferometer — experimental data acquisition model.
Live camera preview, timed data collection, and comparison trigger.
Run standalone: python experimental_model.py
"""

import sys
import os
import time
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QPushButton, QDoubleSpinBox, QFormLayout,
    QSplitter, QMessageBox, QFileDialog, QStatusBar
)
from PyQt5.QtCore import Qt, QTimer

from physics import compute_fft, intensity_profile, wavevector, interference_angle, build_x_axis
from camera_interface import SimulatedCamera
from comparison import ComparisonWindow


# ─── main window ────────────────────────────────────────────────

class ExperimentalModelWindow(QMainWindow):
    LIVE_FPS = 30  # target refresh rate for live preview

    def __init__(self, camera=None):
        super().__init__()
        self.setWindowTitle("Mach-Zehnder Interferometer — Experimental Model")
        self.resize(1400, 900)

        self.camera = camera or SimulatedCamera()
        self.camera.connect()

        self._collecting = False
        self._collected_frames = []
        self._collection_start = None
        self._collection_duration = 5.0

        pg.setConfigOptions(antialias=True)
        self._build_ui()
        self._connect_signals()

        self._live_timer = QTimer()
        self._live_timer.timeout.connect(self._live_tick)
        self._live_timer.start(int(1000 / self.LIVE_FPS))

    # ── UI construction ──

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # left: plots
        splitter = QSplitter(Qt.Vertical)

        self.live_plot = pg.PlotWidget(title="Live Camera Feed")
        self.live_plot.setLabel('bottom', 'Position x', units='m')
        self.live_plot.setLabel('left', 'Intensity', units='arb.')
        self.live_plot.showGrid(x=True, y=True, alpha=0.3)
        self.live_curve = self.live_plot.plot(pen=pg.mkPen('#FF6B6B', width=1.5))

        self.result_plot = pg.PlotWidget(title="Averaged Measurement")
        self.result_plot.setLabel('bottom', 'Position x', units='m')
        self.result_plot.setLabel('left', 'Intensity', units='arb.')
        self.result_plot.showGrid(x=True, y=True, alpha=0.3)
        self.result_curve = self.result_plot.plot(pen=pg.mkPen('#4ECDC4', width=2))

        self.fft_plot = pg.PlotWidget(title="FFT of Averaged Measurement")
        self.fft_plot.setLabel('bottom', 'Spatial frequency', units='1/m')
        self.fft_plot.setLabel('left', 'Magnitude', units='arb.')
        self.fft_plot.showGrid(x=True, y=True, alpha=0.3)
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen('#FFE66D', width=2))

        splitter.addWidget(self.live_plot)
        splitter.addWidget(self.result_plot)
        splitter.addWidget(self.fft_plot)
        layout.addWidget(splitter, stretch=3)

        # right: controls
        ctrl = QWidget()
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setAlignment(Qt.AlignTop)

        # collection settings
        coll_box = QGroupBox("Data Collection")
        coll_layout = QFormLayout(coll_box)

        self.spin_duration = QDoubleSpinBox()
        self.spin_duration.setRange(0.5, 300.0)
        self.spin_duration.setValue(5.0)
        self.spin_duration.setSuffix(" s")
        self.spin_duration.setDecimals(1)
        coll_layout.addRow("Duration:", self.spin_duration)

        self.btn_start = QPushButton("Start Collection")
        self.btn_start.setStyleSheet("padding: 8px; font-weight: bold;")
        coll_layout.addRow(self.btn_start)

        self.btn_stop = QPushButton("Stop Collection")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("padding: 8px;")
        coll_layout.addRow(self.btn_stop)

        self.lbl_status = QLabel("Idle")
        coll_layout.addRow("Status:", self.lbl_status)

        self.lbl_frames = QLabel("0 frames")
        coll_layout.addRow("Collected:", self.lbl_frames)

        ctrl_layout.addWidget(coll_box)

        # actions
        act_box = QGroupBox("Actions")
        act_layout = QVBoxLayout(act_box)

        self.btn_save = QPushButton("Save Data to CSV")
        self.btn_save.setEnabled(False)
        act_layout.addWidget(self.btn_save)

        self.btn_compare = QPushButton("Generate Comparison")
        self.btn_compare.setEnabled(False)
        act_layout.addWidget(self.btn_compare)

        ctrl_layout.addWidget(act_box)

        # info
        info_box = QGroupBox("Measurement Info")
        info_layout = QVBoxLayout(info_box)
        self.lbl_peak_freq = QLabel("Peak freq: —")
        self.lbl_n_frames = QLabel("Total frames: —")
        info_layout.addWidget(self.lbl_peak_freq)
        info_layout.addWidget(self.lbl_n_frames)
        ctrl_layout.addWidget(info_box)

        ctrl_layout.addStretch()
        layout.addWidget(ctrl, stretch=1)

        self.statusBar().showMessage("Ready — live preview active")

    # ── signal wiring ──

    def _connect_signals(self):
        self.btn_start.clicked.connect(self._start_collection)
        self.btn_stop.clicked.connect(self._stop_collection)
        self.btn_save.clicked.connect(self._save_data)
        self.btn_compare.clicked.connect(self._open_comparison)

    # ── live feed ──

    def _live_tick(self):
        frame = self.camera.get_frame()
        x = self.camera.get_pixel_positions()
        self.live_curve.setData(x, frame)

        if self._collecting:
            self._collected_frames.append(frame)
            elapsed = time.time() - self._collection_start
            n = len(self._collected_frames)
            self.lbl_frames.setText(f"{n} frames")
            self.lbl_status.setText(f"Collecting… {elapsed:.1f} / {self._collection_duration:.1f} s")

            if elapsed >= self._collection_duration:
                self._stop_collection()

    # ── collection control ──

    def _start_collection(self):
        self._collection_duration = self.spin_duration.value()
        self._collected_frames = []
        self._collection_start = time.time()
        self._collecting = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_save.setEnabled(False)
        self.btn_compare.setEnabled(False)
        self.statusBar().showMessage("Collecting data…")

    def _stop_collection(self):
        self._collecting = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_status.setText("Done")

        if len(self._collected_frames) == 0:
            self.statusBar().showMessage("No frames collected.")
            return

        self._process_collected_data()

    def _process_collected_data(self):
        frames = np.array(self._collected_frames)
        self._averaged = np.mean(frames, axis=0)
        self._x = self.camera.get_pixel_positions()

        self.result_curve.setData(self._x, self._averaged)

        freqs, mags = compute_fft(self._x, self._averaged)
        self._freqs = freqs
        self._mags = mags
        self.fft_curve.setData(freqs, mags)

        # find dominant frequency (skip DC at index 0)
        if len(mags) > 1:
            peak_idx = np.argmax(mags[1:]) + 1
            self.lbl_peak_freq.setText(f"Peak freq: {freqs[peak_idx]:.2e} 1/m")

        n = len(self._collected_frames)
        self.lbl_n_frames.setText(f"Total frames: {n}")
        self.btn_save.setEnabled(True)
        self.btn_compare.setEnabled(True)
        self.statusBar().showMessage(f"Collection done — {n} frames averaged")

    # ── save ──

    def _save_data(self):
        default_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(default_dir, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save averaged data", os.path.join(default_dir, "measurement.csv"),
            "CSV files (*.csv)"
        )
        if not path:
            return
        data = np.column_stack([self._x, self._averaged])
        np.savetxt(path, data, delimiter=',', header='x_position_m,intensity', comments='')
        self.statusBar().showMessage(f"Saved to {path}")

    # ── comparison ──

    def _open_comparison(self):
        if not hasattr(self, '_averaged'):
            QMessageBox.warning(self, "No data", "Collect data first.")
            return
        self._comp_win = ComparisonWindow(self._x, self._averaged)
        self._comp_win.show()

    # ── cleanup ──

    def closeEvent(self, event):
        self._live_timer.stop()
        self.camera.disconnect()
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
