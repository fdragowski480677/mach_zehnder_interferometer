import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")


@pytest.fixture(scope="module")
def app():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("mod,cls", [
    ("theoretical_model", "TheoreticalModelWindow"),
    ("experimental_model", "ExperimentalModelWindow"),
    ("main", "LauncherWindow"),
])
def test_window_opens(app, mod, cls):
    w = getattr(__import__(mod), cls)()
    w.show()
    app.processEvents()
    w.close()


def test_comparison_window_fits_synthetic_data(app):
    from comparison import ComparisonWindow
    from physics import intensity_profile, wavevector
    x = np.linspace(-1e-3, 1e-3, 2000)
    rng = np.random.default_rng(1)
    alpha = np.radians(0.4)
    I = 0.05 + intensity_profile(x, 1.0, wavevector(633e-9), alpha) + 0.01 * rng.normal(size=x.size)
    w = ComparisonWindow(x, I)
    w.show()
    app.processEvents()
    assert abs(w._fit_alpha) == pytest.approx(alpha, rel=0.05)
    w.close()
