"""
Mach-Zehnder interferometer — main launcher.
Run: python main.py
"""

import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QLabel
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont


class LauncherWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mach-Zehnder Interferometer")
        self.setFixedSize(420, 300)

        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(30, 30, 30, 30)

        title = QLabel("Mach-Zehnder\nInterferometer")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        layout.addWidget(title)

        subtitle = QLabel("QOT Lab · CeNT UW")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setFont(QFont("Segoe UI", 10))
        subtitle.setStyleSheet("color: #888;")
        layout.addWidget(subtitle)

        layout.addSpacing(10)

        btn_theory = QPushButton("Theoretical Model")
        btn_theory.setStyleSheet("padding: 12px; font-size: 14px;")
        btn_theory.clicked.connect(self._open_theory)
        layout.addWidget(btn_theory)

        btn_exp = QPushButton("Experimental Model")
        btn_exp.setStyleSheet("padding: 12px; font-size: 14px;")
        btn_exp.clicked.connect(self._open_experiment)
        layout.addWidget(btn_exp)

        layout.addSpacing(10)

        btn_quit = QPushButton("Quit")
        btn_quit.setStyleSheet("padding: 10px; font-size: 13px; background-color: #cc4444; color: white;")
        btn_quit.clicked.connect(self._quit)
        layout.addWidget(btn_quit)

        self._windows = []

    def _open_theory(self):
        from theoretical_model import TheoreticalModelWindow
        w = TheoreticalModelWindow()
        w.show()
        self._windows.append(w)

    def _open_experiment(self):
        from experimental_model import ExperimentalModelWindow
        w = ExperimentalModelWindow()
        w.show()
        self._windows.append(w)


    def _quit(self):
        for w in self._windows:
            w.close()
        QApplication.instance().quit()


def main():
    app = QApplication(sys.argv)
    win = LauncherWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
