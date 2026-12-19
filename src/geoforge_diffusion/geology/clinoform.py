"""Migrating clinoform rollovers and normalized shape functions (Eqs. 7–11)."""

import numpy as np

from .grid import smooth


def _normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi <= lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _shape_profile(x_m: np.ndarray, rollover_m: float, length_m: float, family: str) -> np.ndarray:
    p = np.clip((x_m - (rollover_m - 0.5 * length_m)) / max(length_m, 1e-6), 0.0, 1.0)
    if family == "linear":
        y = p
    elif family == "quadratic":
        y = p**2
    elif family == "exponential":
        y = np.expm1(2.2 * p)
    elif family == "gompertz":
        y = np.exp(-np.exp(-7.0 * (p - 0.45)))
    elif family == "weibull":
        y = 1.0 - np.exp(-np.power(p / 0.62, 2.2))
    elif family == "tanh":
        y = 0.5 + 0.5 * np.tanh(4.5 * (p - 0.5))
    elif family == "sigmoid":
        y = 1.0 / (1.0 + np.exp(-8.0 * (p - 0.5)))
    else:
        raise ValueError(f"Unknown shape family: {family}")
    return _normalize(y)


def clinoform(grid, window, cfg, minimum, rng):
    """Reject crossing or excessively steep packages without switching architectures."""
    for _ in range(64):
        result = _package(grid, window, cfg, minimum, rng)
        if result is not None:
            return result
    raise ValueError("Cannot fit clinoform package. Check model width, depth and dip limit.")


def _package(grid, window, cfg, minimum, rng):
    nx, nz, dx, dz = grid.nx, grid.nz, grid.dx, grid.dz
    x0, z0, width, height = window
    x1 = x0 + width
    x = np.arange(nx) * dx
    span = x[-1]
    focus = (width - 1) * dx
    forward = rng.choice(("left_to_right", "right_to_left")) == "left_to_right"
    distance = x if forward else span - x
    family = rng.choice(cfg["clinoform_shape_families"])
    relief_m = rng.uniform(*cfg["clinoform_relief_range_m"])
    slope = np.tan(np.deg2rad(cfg["clinoform_max_slope_degrees"]))
    margin = max(1.5 * minimum, 30 / dz)
    available = nz - 2 * margin
    if available < 6 * minimum:
        raise ValueError("Grid is too shallow for a clinoform package")

    low, high = cfg["clinoform_progradation_length_range_m"]
    low, high = max(0.12 * span, low), min(1.2 * focus, 0.95 * span, high)
    if high <= low:
        low, high = 0.12 * span, 0.95 * span
    migration = np.clip(rng.uniform(*cfg["clinoform_width_fraction_range"]) * focus, low, high)
    length = np.clip(
        rng.uniform(*cfg["clinoform_profile_length_fraction_range"]) * migration,
        0.18 * focus,
        0.95 * span,
    )
    center = x0 * dx + rng.uniform(*cfg["clinoform_center_x_fraction_range"]) * focus
    if not forward:
        center = span - center
    rt, rb = center + 0.5 * migration, center - 0.5 * migration
    pt = _shape_profile(distance, rt, length, family)
    pb = _shape_profile(distance, rb, length, family)
    delta = np.maximum(pb - pt, 0)
    if delta.max() < 0.08:
        return None
    aggradation = rng.uniform(0.75, 2) * minimum
    target = min(
        rng.uniform(*cfg["clinoform_mean_package_thickness_range_m"]) / dz, 0.58 * available
    )
    relief = max(relief_m / dz, (target - aggradation) / delta.mean())
    gradient = max(np.abs(np.diff(pt)).max(), np.abs(np.diff(pb)).max())
    relief = min(
        relief,
        0.90 * slope * dx / (dz * gradient),
        max(2 * minimum, 0.70 * available - aggradation),
    )

    mid = z0 + rng.uniform(*cfg["clinoform_center_z_fraction_range"]) * height
    dip = np.tan(np.deg2rad(rng.uniform(-0.45, 0.45))) * (x - 0.5 * span) / dz
    noise = _normalize(smooth(rng.normal(size=nx), max(0.16 * nx, 1))) * 2 - 1
    raw_top, raw_base = relief * pt, aggradation + relief * pb
    trend = mid - np.mean(0.5 * (raw_top + raw_base)) + dip + 0.035 * relief * noise
    top = trend + raw_top
    base = top + (raw_base - raw_top)
    shift = max(0, margin - top.min())
    shift += min(0, nz - margin - (base.max() + shift))
    if top.min() + shift < margin - 1e-8:
        return None
    top, base = (top + shift).astype(np.float32), (base + shift).astype(np.float32)

    interval = (base - top).astype(float)
    local = interval[x0:x1]
    active = local[local > max(2.5 * minimum, 0.35 * local.max())]
    if not active.size:
        active = interval[interval > minimum]
    if not active.size:
        active = interval
    spacing = rng.uniform(*cfg["clinoform_surface_spacing_range_m"])
    count = int(np.clip(np.rint(active.mean() * dz / spacing), *cfg["clinoform_layer_count_range"]))
    count = min(count, max(1, int(np.percentile(active, 35) / minimum)))

    horizons = [top]
    common = top.astype(float) - relief * pt
    for i in range(1, count):
        eta = i / count
        rollover = (1 - eta) * rt + eta * rb
        profile = _shape_profile(distance, rollover, length, family)
        horizons.append(common + eta * aggradation + relief * profile)
    stack = np.vstack([*horizons, base])
    stack = np.maximum.accumulate(np.clip(stack, top, base), axis=0).astype(np.float32)
    if np.abs(np.diff(stack, axis=1)).max() * dz / dx > slope + 1e-8:
        return None
    return stack, dict(forward=bool(forward), span=span, top=rt, base=rb, length=length)
