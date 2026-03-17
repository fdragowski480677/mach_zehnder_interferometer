"""Verify polarization + updated imports."""
from physics import *
import numpy as np

# polarization test: initial at 45deg, arms at 0 and 90, final at 45
ea, eb = beam_amplitudes(1.0, np.pi/4, 0, np.pi/2, np.pi/4)
print(f"Polarization test: eps_a={ea:.4f}, eps_b={eb:.4f}")
assert abs(abs(ea) - abs(eb)) < 0.01, "symmetric setup should give equal amplitudes"

# asymmetric: arm A at 45deg, arm B at 0
ea2, eb2 = beam_amplitudes(1.0, np.pi/4, np.pi/4, 0, np.pi/4)
print(f"Asymmetric: eps_a={ea2:.4f}, eps_b={eb2:.4f}")

# test imports
import theoretical_model
print("theoretical_model imported OK")

# alpha should be linked
print("All checks passed!")
