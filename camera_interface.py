"""
Camera abstraction layer for the experimental model.
Provides: SimulatedCamera (testing) and BaslerCamera (real hardware via pypylon).
"""

import numpy as np
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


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
    def get_raw_frame(self):
        """Return a full 2-D frame (numpy array) for saving as bitmap."""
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

    def get_raw_frame(self):
        """Simulated 2D frame — single row repeated."""
        profile = self.get_frame()
        return np.tile(profile, (64, 1))  # 64 rows for a thin strip

    def get_pixel_positions(self):
        if self._x is None:
            raise RuntimeError("Camera not connected.")
        return self._x.copy()

    def disconnect(self):
        self._connected = False


class BaslerCamera(CameraInterface):
    """
    Basler GigE camera via pypylon.
    Uses direct pypylon calls (not pyQOTCam) to avoid PyQt6 dependency.
    """

    def __init__(self, ip_address=None, pixel_size=3.45e-6,
                 pixel_format='Mono12', exposure_us=5000):
        """
        Parameters
        ----------
        ip_address : str or None — camera IP (e.g. '172.29.1.51'). None = first available.
        pixel_size : float — sensor pixel pitch in meters (default 3.45 µm for typical Basler)
        pixel_format : str — 'Mono8', 'Mono12', 'Mono16'
        exposure_us : int — exposure time in microseconds
        """
        self.ip_address = ip_address
        self.pixel_size = pixel_size
        self.pixel_format = pixel_format
        self.exposure_us = exposure_us
        self._camera = None
        self._connected = False
        self._width = 0
        self._height = 0
        self._x = None

    def connect(self):
        try:
            import pypylon.pylon as py
        except ImportError:
            raise ImportError(
                "pypylon not installed. Install with: pip install pypylon\n"
                "Or use SimulatedCamera for testing."
            )

        tlf = py.TlFactory.GetInstance()

        if self.ip_address:
            # connect by IP
            dev_info = py.DeviceInfo()
            dev_info.SetPropertyValue('IpAddress', self.ip_address)
            self._camera = py.InstantCamera(tlf.CreateDevice(dev_info))
        else:
            # first available camera
            devices = tlf.EnumerateDevices()
            if not devices:
                raise RuntimeError("No Basler cameras found.")
            self._camera = py.InstantCamera(tlf.CreateDevice(devices[0]))

        self._camera.Open()

        # configure
        try:
            self._camera.ExposureAuto.SetValue('Off')
        except Exception:
            pass

        # set exposure
        for attr in ['ExposureTimeRaw', 'ExposureTimeAbs', 'ExposureTime']:
            try:
                getattr(self._camera, attr).SetValue(self.exposure_us)
                break
            except Exception:
                continue

        # set pixel format
        try:
            self._camera.PixelFormat.Value = self.pixel_format
        except Exception:
            logger.warning(f"Could not set pixel format to {self.pixel_format}")

        # GigE optimizations
        try:
            self._camera.StreamGrabber.AutoPacketSize.SetValue(True)
            self._camera.StreamGrabber.MaxNumBuffer.SetValue(20)
        except Exception:
            pass

        # read dimensions
        self._width = self._camera.Width.Value
        self._height = self._camera.Height.Value

        # compute x positions
        half = self._width * self.pixel_size / 2
        self._x = np.linspace(-half, half, self._width)

        self._connected = True
        logger.info(f"Basler camera connected: {self._width}x{self._height}, "
                     f"pixel size = {self.pixel_size*1e6:.2f} um")

    def get_raw_frame(self):
        """Grab a single full 2D frame."""
        if not self._connected:
            raise RuntimeError("Camera not connected.")
        import pypylon.pylon as py
        result = self._camera.GrabOne(5000)  # 5s timeout
        if result.GrabSucceeded():
            return result.Array.copy()
        else:
            raise RuntimeError(f"Grab failed: {result.ErrorDescription}")

    def get_frame(self):
        """Grab a frame and collapse to 1D by averaging rows."""
        raw = self.get_raw_frame()
        return np.mean(raw.astype(float), axis=0)

    def get_pixel_positions(self):
        if self._x is None:
            raise RuntimeError("Camera not connected.")
        return self._x.copy()

    def set_exposure(self, us):
        """Set exposure time in microseconds."""
        if not self._connected:
            return
        for attr in ['ExposureTimeRaw', 'ExposureTimeAbs', 'ExposureTime']:
            try:
                getattr(self._camera, attr).SetValue(int(us))
                self.exposure_us = us
                break
            except Exception:
                continue

    def set_gain(self, value):
        """Set camera gain."""
        if not self._connected:
            return
        for attr in ['GainRaw', 'GainAbs', 'Gain']:
            try:
                getattr(self._camera, attr).SetValue(value)
                break
            except Exception:
                continue

    def set_roi(self, x, y, width, height):
        """Set region of interest."""
        if not self._connected:
            return
        try:
            self._camera.OffsetX.SetValue(0)
            self._camera.OffsetY.SetValue(0)
            self._camera.Width.SetValue(width)
            self._camera.Height.SetValue(height)
            self._camera.OffsetX.SetValue(x)
            self._camera.OffsetY.SetValue(y)
            self._width = width
            self._height = height
            half = self._width * self.pixel_size / 2
            self._x = np.linspace(-half, half, self._width)
        except Exception as e:
            logger.error(f"Failed to set ROI: {e}")

    def disconnect(self):
        if self._camera is not None:
            try:
                self._camera.Close()
            except Exception:
                pass
        self._connected = False
