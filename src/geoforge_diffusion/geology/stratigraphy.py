"""Positive layer thicknesses, erosional truncation and Markov lithology (Eqs. 1–12)."""

import numpy as np

from .clinoform import clinoform
from .grid import smooth


def choose_style(cfg, rng, style):
    if style != "mixed":
        if style not in ("layered", "unconformity", "clinoform"):
            raise ValueError(f"Unknown architecture: {style}")
        if style != "layered":
            rng.random()  # A forced style uses one probability-one draw, as in Figure 7.
        return style
    for name in ("clinoform", "unconformity"):
        probability = cfg[name + "_probability"]
        if probability > 0 and rng.random() < probability:
            return name
    return "layered"


def _noise(nx, rng, sigma):
    v = smooth(rng.normal(size=nx), sigma, radius=4)
    v -= v.mean()
    return v / max(v.std(), 1e-6)


def _layers(top, base, count, grid, cfg, minimum, rng):
    """Allocate the free thickness independently in each trace (Eqs. 2–5)."""
    interval = base - top
    available = interval.astype(float) - count * minimum
    if available.min() < 0:
        raise ValueError("Insufficient thickness for the requested number of layers")
    weights = rng.lognormal(0, cfg["mean_thickness_jitter"], count)
    weights = weights / weights.sum() * round(float(interval.mean()))
    raw = []
    for weight in weights:
        length = rng.uniform(*cfg["thickness_correlation_length_range_m"])
        raw.append(weight * np.exp(cfg["thickness_sigma"] * _noise(grid.nx, rng, length / grid.dx)))
    raw = np.vstack(raw)
    thickness = minimum + raw / np.maximum(raw.sum(axis=0), 1e-6) * available
    return np.vstack([top, top + np.cumsum(thickness, axis=0)[:-1], base]).astype(np.float32)


def _erosion(grid, cfg, minimum, rng):
    margin = max(cfg["unconformity_min_sequence_thickness_m"] / grid.dz, 4 * minimum)
    if 2 * margin >= grid.nz:
        raise ValueError("Grid too shallow to accommodate both depositional sequences")
    low, high = cfg["unconformity_depth_fraction_range"]
    center = rng.uniform(max(low * grid.nz, margin), min(high * grid.nz, grid.nz - margin))
    x = (np.arange(grid.nx) - 0.5 * (grid.nx - 1)) * grid.dx
    dip = np.deg2rad(rng.uniform(*cfg["unconformity_dip_degrees_range"]))
    relief = rng.uniform(*cfg["unconformity_relief_range_m"])
    wavelength = rng.uniform(*cfg["unconformity_wavelength_range_m"])
    z = (
        center
        + np.tan(dip) * x / grid.dz
        + relief / grid.dz * _noise(grid.nx, rng, wavelength / grid.dx)
    )
    slope = np.max(np.abs(np.diff(z)) * grid.dz / grid.dx)
    limit = np.tan(np.deg2rad(cfg["unconformity_max_slope_degrees"]))
    if slope > limit:
        z = z.mean() + (z - z.mean()) * (limit / slope)
    return np.clip(z, margin, grid.nz - margin).astype(np.float32)


def framework(grid, window, cfg, style, rng):
    """Return global horizons and the first layer of the older sequence, if present."""
    minimum = cfg["min_layer_thickness_m"] / grid.dz
    top = np.zeros(grid.nx, np.float32)
    bottom = np.full(grid.nx, grid.nz, np.float32)

    def count(interval):
        mean = rng.uniform(*cfg["mean_layer_thickness_range_m"])
        target = round(round(float(np.mean(interval))) * grid.dz / mean)
        return max(1, min(target, int(np.min(interval) / minimum)))

    def layers(a, b, n):
        return _layers(a, b, n, grid, cfg, minimum, rng)

    if style == "layered":
        return layers(top, bottom, count(bottom)), None, None
    if style == "unconformity":
        surface = _erosion(grid, cfg, minimum, rng)
        n, m = count(surface), count(bottom - surface)
        upper = layers(top, surface, n)
        old = layers(top, bottom, m + int(rng.integers(2, 5)))[1:-1]
        preserved = old[np.any(old > surface + 0.25 * minimum, axis=1)]
        lower = (
            np.maximum(preserved, surface) if len(preserved) else layers(surface, bottom, m)[1:-1]
        )
        return np.vstack([upper, lower, bottom]), n, None

    package, info = clinoform(grid, window, cfg, minimum, rng)
    n, m = count(package[0]), count(bottom - package[-1])
    upper = layers(top, package[0], n)
    lower = layers(package[-1], bottom, m)
    info["start"], info["stop"] = n, n + len(package) - 1
    horizons = np.vstack([upper[:-1], package, lower[1:]])
    info["rgt"] = np.linspace(0, 1, len(horizons), dtype=np.float32)[[n, info["stop"]]]
    return horizons, None, info


def lithology(count, boundary, cfg, rng):
    """Reinitialize the four-state Markov chain at each unconformity."""
    states = np.empty(count, dtype=np.int16)
    for i in range(count):
        p = cfg["initial"] if i == 0 or i == boundary else cfg["transition"][states[i - 1]]
        states[i] = rng.choice(4, p=p)
    return states


def interpolate_rgt(horizons: np.ndarray, nz: int) -> tuple[np.ndarray, np.ndarray]:
    n_layers, nx = horizons.shape[0] - 1, horizons.shape[1]
    z = np.arange(nz, dtype=np.float64) + 0.5
    rgt = np.empty((nx, nz), dtype=np.float32)
    layer_id = np.empty((nx, nz), dtype=np.int32)
    for ix in range(nx):
        h = horizons[:, ix].astype(np.float64)
        ids = np.searchsorted(h, z, side="right") - 1
        ids = np.clip(ids, 0, n_layers - 1).astype(np.int32)
        top = h[ids]
        base = h[ids + 1]
        frac = np.clip((z - top) / np.maximum(base - top, 1e-6), 0.0, 1.0)
        rgt[ix] = ((ids.astype(np.float64) + frac) / float(n_layers)).astype(np.float32)
        layer_id[ix] = ids
    return rgt, layer_id
