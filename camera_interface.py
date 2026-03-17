"""
Camera abstraction layer for the experimental model.
Provides a pluggable interface: swap SimulatedCamera for RealCamera
once the actual camera protocol is known.
"""

import numpy as np
from abc import ABC, abstractmethod


class CameraInterface(ABC):
    """Base class — every camera backend must implement these."""

    @abstractmethod
    def connect(self):
        """Open connection / initialize hardware."""
        ...

    @abstractmethod
    def get_frame(self):
        """
        Return a single 1-D intensity profile (numpy array).
        The array represents pixel intensities along the horizontal
        axis of the sensor.
        """
        ...

    @abstractmethod
    def disconnect(self):
        """Release resources."""
        ...

    @abstractmethod
    def get_pixel_positions(self):
        """Return x-axis positions (meters) corresponding to each pixel."""
        ...


class SimulatedCamera(CameraInterface):
    """
    Generates synthetic interference fringes + Gaussian noise.
    Useful for developing and testing the GUI before the real camera is connected.
    """

    def __init__(self, n_pixels=1024, pixel_size=5.2e-6,
                 wavelength=633e-9, alpha=0.01, noise_level=0.05):
        self.n_pixels = n_pixels
        self.pixel_size = pixel_size
        self.wavelength = wavelength
        self.alpha = alpha
        self.noise_level = noise_level
        self._connected = False
        self._x = None

    def connect(self):
        half = self.n_pixels * self.pixel_size / 2
        self._x = np.linspace(-half, half, self.n_pixels)
        self._connected = True

    def get_frame(self):
        if not self._connected:
            raise RuntimeError("Camera not connected. Call connect() first.")
        k0 = 2 * np.pi / self.wavelength
        signal = 0.5 + 0.5 * np.cos(2 * k0 * self.alpha * self._x)
        noise = np.random.normal(0, self.noise_level, self.n_pixels)
        return np.clip(signal + noise, 0, None)

    def get_pixel_positions(self):
        if self._x is None:
            raise RuntimeError("Camera not connected.")
        return self._x.copy()

    def disconnect(self):
        self._connected = False


# placeholder for the real camera — fill in once protocol is known
class RealCamera(CameraInterface):
    """TODO: implement once camera data format is defined."""

    def connect(self):
        raise NotImplementedError("RealCamera not implemented yet.")

    def get_frame(self):
        raise NotImplementedError

    def get_pixel_positions(self):
        raise NotImplementedError

    def disconnect(self):
        pass
