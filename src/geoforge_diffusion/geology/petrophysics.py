"""Lithology-dependent properties on the flattened x–RGT grid (Eqs. 12, 25–30)."""

from dataclasses import dataclass

import numpy as np

from .grid import smooth


@dataclass(frozen=True)
class Properties:
    vclay: np.ndarray
    porosity: np.ndarray
    water_saturation: np.ndarray
    feldspar: np.ndarray
    compaction: np.ndarray
    cement: np.ndarray
    prior: dict


def _first_crossing(rgt, values, tau):
    """Invert each trace on its first crossing when a reverse fault repeats strata."""
    if np.all(np.diff(rgt) > 0):
        return np.interp(tau, rgt, values)
    # Search on the running maximum, then interpolate on the actual rising segment.
    hi = np.searchsorted(np.maximum.accumulate(rgt), tau.clip(rgt[0], rgt.max()))
    lo = np.maximum(hi - 1, 0)
    gap = rgt[hi] - rgt[lo]
    weight = np.divide(tau - rgt[lo], gap, out=np.zeros_like(tau, dtype=float), where=gap > 0)
    return values[lo] + weight.clip(0, 1) * (values[hi] - values[lo])


def _clinoform_scores(section, x_nodes, tau, fabric, cfg, dx):
    """Interpolate the four lithology bounds along the migrating rollover (Eq. 12)."""
    info = section.clinoform
    top, base = info["rgt"]
    eta = np.clip((tau - top) / (base - top), 0, 1)
    rollover = (1 - eta) * info["top"] + eta * info["base"]
    width = info["length"] * cfg["clinoform_fabric_transition_width_fraction"]
    scores = np.broadcast_to(fabric[:, None], (len(tau), len(x_nodes))).astype(float)
    for col, i in enumerate(x_nodes):
        rgt = section.rgt[i].astype(float)
        dist = _first_crossing(rgt, section.source_x[i].astype(float) * dx, tau)
        if not info["forward"]:
            dist = info["span"] - dist
        p = np.clip((dist - (rollover - 0.5 * width)) / width, 0, 1)
        transition = p * p * (3 - 2 * p)
        mask = (tau >= top) & (tau < base) & (tau >= rgt[0]) & (tau <= rgt.max())
        scores[mask, col] += cfg["clinoform_fabric_amplitude"] * (1 - 2 * transition[mask])
    return np.clip(scores, 0, 3)


def _latent_fields(x, layer, cfg, rng):
    """Cross-property and lateral covariance. Vertical recursion stops at layer contacts."""
    length = rng.uniform(*cfg["lateral_correlation_range_m"])
    distance = np.abs(x[:, None] - x[None, :]) / length
    covariance = (1 - cfg["nugget"]) * np.exp(-distance)
    np.fill_diagonal(covariance, 1 + 1e-6)
    lateral = np.linalg.cholesky(covariance)
    coupling = np.linalg.cholesky(np.asarray(cfg["correlation"]) + 1e-6 * np.eye(3))
    persistence = cfg["rgt_persistence"]
    latent = np.empty((3, len(layer), len(x)), np.float32)
    for j, key in enumerate(layer):
        fresh = coupling @ rng.normal(size=(3, len(x))) @ lateral.T
        if j and key == layer[j - 1]:
            previous = latent[:, j - 1].astype(float)
            fresh = persistence * previous + np.sqrt(1 - persistence**2) * fresh
        for field in range(3):
            latent[field, j] = cfg["variance_scale"] * _standardize(fresh[field])
    return latent


def _layer_biases(n, cfg, rng, prior):
    # Layer-scale trends are distinct from the within-layer latent residuals.
    sand = 0.45 * _ar1_noise(n, 0.20, rng) + 0.20 * rng.normal(size=n)
    quality = 0.40 * _ar1_noise(n, 0.18, rng) + 0.22 * rng.normal(size=n)
    fluid = 0.30 * _ar1_noise(n, 0.10, rng) + 0.25 * rng.normal(size=n)
    rates = rng.uniform(*cfg["porosity_compaction_rate_range_per_km"], size=n)
    rates *= rng.uniform(0.85, 1.20) * prior["compaction_rate_scale"]
    return sand, quality, fluid, np.clip(rates, 0.25, 4.5)


def _properties(latent, layer, facies, depth, bias, prior, cfg):
    """Bound clay and limiting porosities, then apply exponential burial compaction."""
    tables = [np.asarray(cfg[k], np.float32) for k in ("vclay", "surface_phi", "floor_phi")]
    sw_lo, sw_hi = cfg["water_saturation_range"]
    preservation = prior["porosity_preservation"]
    values = np.empty_like(latent)
    max_depth = float(depth.max())
    for j, k in enumerate(layer):
        sand, quality, fluid = (latent[i, j] + bias[i][k] for i in range(3))
        if facies.ndim == 1:
            clay_bounds, surface, floor = (t[facies[j]] for t in tables)
        else:
            clay_bounds, surface, floor = (_interpolate_fabric_bounds(t, facies[j]) for t in tables)
        clay = _within_array(clay_bounds, -0.90 * sand + 0.12 * fluid)
        phi0 = _within_array(surface, 0.40 * quality + 0.22 * sand + 0.28 * preservation)
        phi_min = _within_array(floor, 0.34 * quality + 0.16 * sand + 0.36 * preservation)
        trend = phi_min + (phi0 - phi_min) * np.exp(-bias[3][k] * (depth[j] / 1000.0))
        phi = np.clip(trend - 0.026 * clay + 0.014 * quality, 0.01, 0.45)
        score = 0.28 + 0.42 * clay + 0.10 * (depth[j] / max_depth) - 0.08 * sand + 0.16 * fluid
        values[:, j] = clay, phi, np.clip(sw_lo + (sw_hi - sw_lo) * score, sw_lo, sw_hi)
    return values


def _back_map(nodes, x_nodes, tau, rgt):
    """Evaluate each field at deformed RGT, averaging 3 × 9 subcell locations."""
    nx, nz = rgt.shape
    x, z = np.arange(nx), np.arange(nz)
    flat = np.array([[np.interp(x, x_nodes, row) for row in field] for field in nodes], np.float32)
    sample_z = (z[:, None] + np.linspace(-0.45, 0.45, 9)).ravel()
    fields = np.empty((3, nx, nz), np.float32)
    for i in x:
        total = np.zeros((3, nz))
        for sx in np.clip(i + np.array([-0.35, 0, 0.35]), 0, nx - 1):
            a = int(sx)
            b = min(a + 1, nx - 1)
            w = sx - a
            tau_z = (1 - w) * np.interp(sample_z, z, rgt[a]) + w * np.interp(sample_z, z, rgt[b])
            for k, field in enumerate(flat):
                value = np.interp(tau_z, tau, field[:, a])
                if w > 0:
                    value = (1 - w) * value + w * np.interp(tau_z, tau, field[:, b])
                total[k] += value.reshape(nz, -1).mean(axis=1)
        fields[:, i] = total / 3
    return fields


def _flat_grid(section, grid, cfg):
    ids, first = np.unique(section.layer, return_index=True)
    means = np.array([np.nanmean(section.rgt[section.layer == i]) for i in ids])
    order = np.argsort(means)
    n = max(16, len(ids) * cfg["nodes_per_layer"] + 1)
    tau = np.linspace(0, 1, n)
    layer = np.abs(means[order, None] - tau).argmin(axis=0)
    fabric = section.lithology.ravel()[first[order]][layer]
    depth = np.empty((grid.nx, n))
    z = np.arange(grid.nz) * grid.dz
    for i, trace in enumerate(section.rgt):
        depth[i] = _first_crossing(trace.astype(float), z, tau)
    return tau, layer, fabric, np.median(depth, axis=0).astype(np.float32), len(ids)


def _texture(grid, sigma, rng):
    field = rng.normal(size=(grid.nx, grid.nz))
    field = smooth(field, sigma[0] / grid.dx)
    return _standardize(smooth(field, sigma[1] / grid.dz, axis=1))


def simulate(section, grid, cfg, rng):
    prior = _sample_rock_physics_prior(rng)
    tau, layer, fabric, depth, count = _flat_grid(section, grid, cfg)
    step = max(1, round(cfg["x_spacing_m"] / grid.dx))
    x = np.unique(np.r_[0 : grid.nx : step, grid.nx - 1])
    bias = _layer_biases(count, cfg, rng, prior)
    latent = _latent_fields(x.astype(float) * grid.dx, layer, cfg, rng)

    def to_depth(scores):
        nodes = _properties(latent, layer, scores, depth, bias, prior, cfg)
        return _back_map(nodes, x, tau, section.rgt)

    fields = to_depth(fabric)
    if section.clinoform is not None and cfg["clinoform_fabric_amplitude"] > 0:
        scores = _clinoform_scores(section, x, tau, fabric, cfg, grid.dx)
        start, stop = section.clinoform["start"], section.clinoform["stop"]
        inside = (section.layer >= start) & (section.layer < stop)
        fields[:, inside] = to_depth(scores)[:, inside]
    clay, phi, sw = fields

    # Preserve the random stream used by the research version's diagnostic trace picks.
    spacing = rng.uniform(1050, 1800)
    picks = max(2, min(len(x), round((grid.nx - 1) * grid.dx / max(spacing, grid.dx))))
    interior = np.count_nonzero((x >= int(0.02 * grid.nx)) & (x <= int(0.98 * grid.nx)))
    if (interior if interior >= picks else len(x)) > picks:
        rng.random(picks)

    texture = _texture(grid, cfg["compaction_texture_sigma_m"], rng)
    scale = (
        max(rng.uniform(*cfg["compaction_depth_scale_m"]), grid.dz)
        * prior["compaction_depth_scale_factor"]
    )
    z = np.arange(grid.nz, dtype=np.float32) * grid.dz
    curve = 1 - np.exp(-np.power(z / scale, prior["compaction_curve_power"]))
    compaction = np.clip(prior["compaction_amplitude"] * curve + 0.05 * texture, 0, 1)
    cement = np.clip(
        prior["cement_base"]
        + prior["cement_compaction_weight"] * compaction
        + prior["cement_porosity_weight"] * (1 - phi / 0.45),
        0,
        1,
    )
    noise = _texture(grid, cfg["feldspar_texture_sigma_m"], rng)
    feldspar = (1 - clay) * (0.08 + 0.10 * (1 / (1 + np.exp(-noise))))
    return Properties(clay, phi, sw, feldspar, compaction, cement, prior)


def _sample_rock_physics_prior(rng: np.random.Generator) -> dict[str, float]:
    burial = float(np.clip(rng.normal(), -2.0, 2.0))
    preservation = float(np.clip(-0.55 * burial + 0.84 * rng.normal(), -2.0, 2.0))
    cementation = float(np.clip(0.35 * burial + 0.94 * rng.normal(), -2.0, 2.0))
    frame = float(np.clip(0.45 * cementation + 0.25 * burial + 0.86 * rng.normal(), -2.0, 2.0))

    return {
        "porosity_preservation": preservation,
        "compaction_rate_scale": float(
            np.clip(np.exp(0.25 * burial - 0.22 * preservation), 0.40, 1.85)
        ),
        "compaction_depth_scale_factor": float(
            np.clip(np.exp(-0.25 * burial + 0.22 * preservation), 0.60, 1.70)
        ),
        "compaction_amplitude": float(
            np.clip(0.72 + 0.10 * burial - 0.08 * preservation, 0.48, 0.98)
        ),
        "compaction_curve_power": float(
            np.clip(np.exp(0.12 * burial - 0.10 * preservation + 0.18 * rng.normal()), 0.65, 1.55)
        ),
        "cement_base": float(np.clip(0.11 + 0.025 * cementation, 0.05, 0.18)),
        "cement_compaction_weight": float(
            np.clip(0.38 + 0.13 * cementation + 0.04 * burial, 0.18, 0.70)
        ),
        "cement_porosity_weight": float(
            np.clip(0.18 + 0.05 * cementation - 0.04 * preservation, 0.08, 0.32)
        ),
        "frame_base": float(np.clip(0.15 + 0.02 * frame, 0.10, 0.20)),
        "frame_cement_weight": float(np.clip(0.40 + 0.08 * cementation + 0.04 * frame, 0.25, 0.60)),
        "frame_compaction_weight": float(np.clip(0.18 + 0.05 * burial + 0.03 * frame, 0.08, 0.32)),
        "frame_stiffness_scale": float(np.clip(np.exp(0.10 * frame), 0.78, 1.25)),
        "frame_min": 0.18,
    }


def _interpolate_fabric_bounds(
    table: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.arange(table.shape[0], dtype=np.float64)
    return np.interp(scores, ids, table[:, 0]), np.interp(scores, ids, table[:, 1])


def _within_array(
    bounds: tuple[float | np.ndarray, float | np.ndarray], values: np.ndarray
) -> np.ndarray:
    lo = bounds[0] if isinstance(bounds[0], np.ndarray) else float(bounds[0])
    hi = bounds[1] if isinstance(bounds[1], np.ndarray) else float(bounds[1])
    return (0.5 * (lo + hi) + 0.5 * (hi - lo) * np.tanh(values)).astype(np.float32)


def _ar1_noise(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    values = np.empty(n, dtype=np.float64)
    values[0] = rng.normal()
    scale = np.sqrt(max(1.0 - rho**2, 1e-6))
    for i in range(1, n):
        values[i] = rho * values[i - 1] + scale * rng.normal()
    return _standardize(values)


def _standardize(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    return ((values - values.mean()) / max(values.std(), 1e-6)).astype(np.float32)
