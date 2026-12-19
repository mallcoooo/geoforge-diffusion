"""Sampling geometry. Depth sections use [trace, depth] in sample coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    nx: int
    nz: int
    dx: float
    dz: float

    def __post_init__(self):
        if min(self.nx, self.nz) < 2 or not (self.dx > 0 and self.dz > 0):
            raise ValueError("Grid dimensions must exceed one and spacings must be positive")


@dataclass(frozen=True)
class Section:
    rgt: np.ndarray
    layer: np.ndarray
    lithology: np.ndarray
    source_x: np.ndarray
    clinoform: dict | None


def smooth(values, sigma, axis=0, *, radius=3, mode="reflect"):
    """Separable Gaussian convolution. Sigma is measured in grid cells."""
    if sigma <= 0.5:
        return values
    width = int(np.ceil(radius * sigma))
    x = np.arange(-width, width + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    pad = [(0, 0)] * values.ndim
    pad[axis] = (width, width)
    padded = np.pad(values, pad, mode=mode)
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), axis, padded)
