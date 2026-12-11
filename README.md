# Mach-Zehnder Interferometer

**Quantum Optics Lab (QOT) · Centre of New Technologies (CeNT) · University of Warsaw**

Interactive simulation and data acquisition toolkit for a Mach-Zehnder interferometer experiment.
Developed under the supervision of Wojciech Wasilewski in the lab of Michal Parniak-Niedojadlo.

## Features

- **Theoretical Model** — interactive plots of two-beam interference with adjustable parameters
  - *Wave Superposition* tab: individual beam fields E_a, E_b, superposition, intensity, FFT
  - *MZ Geometry* tab: fringe pattern from interferometer arm length and beam separation
  - *Wave Oscilloscope* tab: time-animated E(x,t) with play/pause/reset, animated MZ diagram
- **Experimental Model** — live camera feed, timed data collection, CSV export
- **Comparison** — curve fitting of theory to experiment, residuals, FFT comparison

## Optical Setup

```
L (laser) + Collimator
    |
  C_in (polarizer, 45 deg)
    |
  P1 (beam splitter)
   / \
  /   \
C_a   C_b    (arm polarizers)
 |     |
Z_a   Z_b    (mirrors)
  \   /
   \ /
  P2 (recombination beam splitter)
    |
  C_out (polarizer)
    |
  Camera
```

## Theory

Two plane waves crossing at angle 2*alpha produce interference fringes:

```
E(x) = eps_a * exp(i*k0*alpha*x) + eps_b * exp(-i*k0*alpha*x)

I(x) = |eps_i|^2 * (1/2 + 1/2 * cos(2*k0*alpha*x))

Fringe spacing:  Dx = lambda / (2*sin(alpha))
Small angle:     Dx ~ lambda / (2*alpha)
Geometry:        alpha = arctan(d / (2*l))     (half of the crossing angle)
```

Where: `k0 = 2*pi/lambda`, `l` = arm length, `d` = beam separation.

Unequal amplitudes (different arm polarizers) give

```
I(x) = eps_a^2 + eps_b^2 + 2*eps_a*eps_b*cos(2*k0*alpha*x)
V    = 2*eps_a*eps_b / (eps_a^2 + eps_b^2)        (fringe visibility)
```

(`physics.intensity_two_beams`, `physics.fringe_visibility`).

Beam amplitudes depend on polarizer angles via Malus's law:
```
eps_a = E0 * cos(theta_Ca - theta_in) * cos(theta_out - theta_Ca)
eps_b = E0 * cos(theta_Cb - theta_in) * cos(theta_out - theta_Cb)
```

## Setup

Requires Python 3 with a virtual environment. Tested on WSL (Kali Linux).

```bash
source ~/venv/bin/activate
pip install -r requirements.txt        # numpy scipy pyqtgraph PyQt5
pip install pytest                     # only for the tests
```

## Usage

```bash
cd mach_zehnder_interferometer
python main.py
```

Or run individual modules:
```bash
python theoretical_model.py   # theory only
python experimental_model.py  # experiment only
```

## Tests

```bash
python -m pytest        # physics formulas + headless smoke tests of the windows
```

## Project Structure

| File | Description |
|------|-------------|
| `main.py` | Launcher window |
| `physics.py` | Core calculations (wavevector, intensity, FFT, polarization) |
| `theoretical_model.py` | Interactive theory GUI (3 tabs) |
| `oscilloscope.py` | Time-animated wave viewer + MZ diagram |
| `experimental_model.py` | Live camera + data collection |
| `camera_interface.py` | Camera abstraction (simulated + real placeholder) |
| `comparison.py` | Theory vs experiment fitting (opened from the experimental window; start value of alpha from the FFT) |
| `fringe_analysis.py` | Fringe detection, spacing, visibility and time-series statistics |
| `tests/` | pytest suite |

## License

Internal research project — University of Warsaw, CeNT, QOT Lab.
