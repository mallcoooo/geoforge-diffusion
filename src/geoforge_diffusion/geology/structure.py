"""Compose inverse structural events once for all geological fields (Eqs. 13–24)."""

import numpy as np

from .faults import sample_faults, undo_fault
from .grid import Grid, Section, smooth


def _folds(grid, cfg, rng):
    for _ in range(rng.integers(*cfg["fold_count_range"], endpoint=True)):
        amplitude = rng.uniform(*cfg["fold_amplitude_range_m"])
        if rng.random() < 0.5:
            amplitude = -amplitude
        width = max(rng.uniform(*cfg["fold_width_range_m"]) / 2.355, grid.dx)
        asymmetry = rng.uniform(*cfg["fold_asymmetry_range"])
        gradient = rng.uniform(*cfg["fold_depth_gradient_range"])
        center = rng.uniform(*cfg["fold_center_fraction_range"]) * (grid.nx - 1) * grid.dx
        controls = rng.normal(0, 0.10 * abs(amplitude), rng.integers(4, 7))
        controls[[0, -1]] = 0
        yield amplitude, width, asymmetry, gradient, center, controls


def _fold_shift(grid, folds, max_dip, pad_x=0):
    """Asymmetric basis with linear and long-wavelength endpoint corrections."""
    x = np.arange(grid.nx) * grid.dx
    z = np.linspace(0, 1, grid.nz)
    shift = np.zeros((grid.nx, grid.nz))
    for amplitude, width, asymmetry, gradient, center, controls in folds:
        offset = x - (center + pad_x * grid.dx)
        sigma = width * np.maximum(0.35, np.where(offset < 0, 1 + asymmetry, 1 - asymmetry))
        profile = np.exp(-0.5 * (offset / sigma) ** 2)
        profile -= np.linspace(profile[0], profile[-1], grid.nx)
        relief = np.interp(x, np.linspace(0, x[-1], len(controls)), controls)
        relief = smooth(relief, max(2, 0.04 * grid.nx), mode="edge")
        relief -= np.linspace(relief[0], relief[-1], grid.nx)
        weight = np.clip(1 + gradient * (z - 0.5), 0.55, 1.45)
        shift += (amplitude * profile + relief)[:, None] * weight
    slope = np.abs(np.gradient(shift, grid.dx, axis=0)).max()
    return shift * min(1, np.tan(np.deg2rad(max_dip)) / max(slope, 1e-12))


def history(grid, cfg, rng):
    """Sample in geological order and pad by the cumulative displacement bounds."""
    events = []
    dx = dz = 0.0
    for name in cfg["events"]:
        if name == "tilt":
            angle = rng.uniform(*cfg["tilt_dip_degrees_range"])
            slope = np.tan(np.deg2rad(-angle if rng.random() < 0.5 else angle))
            dz += abs(slope) * 0.5 * (grid.nx - 1) * grid.dx
            events.append((name, slope))
        elif name == "fold":
            folds = list(_folds(grid, cfg, rng))
            limit = cfg["fold_max_limb_dip_degrees"]
            dz += np.abs(_fold_shift(grid, folds, limit)).max()
            events.append((name, (folds, limit)))
        elif name == "fault":
            for fault in sample_faults(grid, cfg, rng):
                dx += abs(fault["slip"] * fault["tx"])
                dz += abs(fault["slip"] * fault["tz"])
                events.append((name, fault))
        else:
            raise ValueError(f"Unknown event: {name}")
    px = int(np.ceil((dx + max(4 * grid.dx, 0.25 * dx)) / grid.dx))
    pz = int(np.ceil(max(dz + 32, 48) / grid.dz))
    padded = Grid(grid.nx + 2 * px, grid.nz + 2 * pz, grid.dx, grid.dz)
    return padded, (px, pz, grid.nx, grid.nz), events


def _bilinear(field, x, z):
    i = np.floor(x).astype(np.int32)
    j = np.floor(z).astype(np.int32)
    ii, jj = np.minimum(i + 1, field.shape[0] - 1), np.minimum(j + 1, field.shape[1] - 1)
    u = x - i.astype(x.dtype)
    v = z - j.astype(z.dtype)
    return (
        (1 - u) * (1 - v) * field[i, j]
        + u * (1 - v) * field[ii, j]
        + (1 - u) * v * field[i, jj]
        + u * v * field[ii, jj]
    )


def _crop(valid, nx, nz):
    """Find a fully supported window, preferring the centre of the padded grid."""
    px, pz = (valid.shape[0] - nx) // 2, (valid.shape[1] - nz) // 2
    if valid[px : px + nx, pz : pz + nz].all():
        return np.s_[px : px + nx, pz : pz + nz]
    sums = np.pad(valid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    counts = sums[nx:, nz:] - sums[:-nx, nz:] - sums[nx:, :-nz] + sums[:-nx, :-nz]
    x, z = np.nonzero(counts == nx * nz)
    if not len(x):
        raise ValueError("No fully supported structural crop. Increase padding.")
    i = np.lexsort((np.abs(z - pz), x, np.abs(x - px)))[0]
    return np.s_[x[i] : x[i] + nx, z[i] : z[i] + nz]


def deform(grid, padded, window, events, rgt, layers, states, clinoform):
    """Interpolate continuous RGT, but resample discrete layer labels by nearest neighbour."""
    px, pz, nx, nz = window
    x, z = np.indices((padded.nx, padded.nz), dtype=float)
    for name, params in reversed(events):
        if name == "fault":
            undo_fault(x, z, grid, px, pz, params)
        elif name == "fold":
            shift = (_fold_shift(padded, *params, px) / grid.dz).astype(np.float32)
            z -= _bilinear(shift, x.clip(0, padded.nx - 1), z.clip(0, padded.nz - 1))
        else:
            axis = np.arange(padded.nx)
            shift = params * ((axis - (padded.nx - 1) / 2) * grid.dx) / grid.dz
            z -= np.interp(x, axis, shift.astype(np.float32))
    # Store displacements in sample units before evaluating the shared inverse map.
    ix, iz = np.indices(x.shape, dtype=np.float32)
    x = ix - (ix - x).astype(np.float32)
    z = iz - (iz - z).astype(np.float32)
    valid = (x >= 0) & (x <= padded.nx - 1) & (z >= 0) & (z <= padded.nz - 1)
    crop = _crop(valid, nx, nz)
    x, z = x[crop].copy(), z[crop]
    layer = layers[np.rint(x).astype(int), np.rint(z).astype(int)]
    return Section(_bilinear(rgt, x, z), layer, states[layer], x, clinoform)
