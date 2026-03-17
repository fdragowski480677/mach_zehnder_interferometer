"""Quick smoke test for the physics module."""
from physics import *
import numpy as np

x = np.linspace(-1e-5, 1e-5, 1000)
k = wavevector(633e-9)
a = interference_angle(0.1, 0.05)
I = intensity_profile(x, 1.0, k, a)
f, m = compute_fft(x, I)

print("physics OK")
print("k0 =", k)
print("alpha =", a, "rad =", np.degrees(a), "deg")
print("max I =", max(I))
print("fringe spacing =", fringe_spacing(633e-9, a) * 1e6, "um")
print("FFT peak freq =", f[np.argmax(m[1:]) + 1])
print("All tests passed.")
