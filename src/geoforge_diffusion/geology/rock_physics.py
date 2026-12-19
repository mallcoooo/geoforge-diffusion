"""Depth-domain elastic parameters and depth-to-time conversion (Section 2.1.5)."""

import numpy as np

from .grid import smooth


def elastic_fields(properties, cfg):
    """Return Vp and Vs in km/s and density in g/cm³, using Table 1 constants."""
    p = properties
    clay, phi, sw = p.vclay, p.porosity, p.water_saturation
    minerals = cfg["quartz"], cfg["clay"], cfg["feldspar"]
    fractions = (1 - clay - p.feldspar, clay, p.feldspar)

    def vrh(column):
        moduli = [row[column] for row in minerals]
        voigt = sum(f * m for f, m in zip(fractions, moduli, strict=True))
        reuss = 1 / sum(f / m for f, m in zip(fractions, moduli, strict=True))
        return (voigt + reuss) * 0.5

    km, gm = vrh(0), vrh(1)
    rhom = sum(f * row[2] for f, row in zip(fractions, minerals, strict=True))

    # Wood mixing of pore fluids.
    kw, rhow = cfg["water"]
    kh, rhoh = cfg["hydrocarbon"]
    kf = 1 / (sw / kw + (1 - sw) / kh)
    rhof = sw * rhow + (1 - sw) * rhoh

    # Critical porosity with compaction and cementation corrections to frame stiffness.
    prior = p.prior
    frame = (
        prior["frame_base"]
        + prior["frame_cement_weight"] * p.cement
        + prior["frame_compaction_weight"] * p.compaction
    )
    frame = np.clip(frame * prior["frame_stiffness_scale"], prior["frame_min"], 0.98)
    stiff = np.clip(1 - phi / cfg["critical_porosity"], 0.08, 1)
    kdry = km * np.clip(0.085 + 0.915 * frame * stiff**0.66, 0.03, 0.94)
    gdry = gm * np.clip(0.055 + 0.945 * frame * stiff**0.78, 0.02, 0.92)
    ksat = _gassmann(kdry, km, kf, phi)
    rho = (1 - phi) * rhom + phi * rhof
    vp = np.sqrt((ksat + 4 * gdry / 3) / rho)
    vs = np.sqrt(gdry / rho)
    return vp, vs, rho


def _gassmann(kdry: np.ndarray, km: np.ndarray, kf: np.ndarray, phi: np.ndarray) -> np.ndarray:
    alpha = 1.0 - kdry / np.maximum(km, 1e-6)
    denom = phi / np.maximum(kf, 1e-6) + (alpha - phi) / np.maximum(km, 1e-6)
    return (kdry + alpha**2 / np.maximum(denom, 1e-6)).astype(np.float32)


def time_section(vp, rho, layer, grid, cfg):
    """Map cell-centred impedance and layer boundaries with the same background Vp."""
    dt = cfg["sample_interval"]
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("sample_interval must be positive")
    sx, sz = cfg["time_velocity_smoothing_sigma_m"]
    background = smooth(vp.astype(float), sx / grid.dx, radius=4, mode="edge")
    background = smooth(background, sz / grid.dz, axis=1, radius=4, mode="edge")
    one_way = grid.dz / (1000 * background)
    cumulative = np.cumsum(one_way, axis=1)
    centres = 2 * (cumulative - 0.5 * one_way)
    # End at the last time supported by every trace, without extrapolating the base.
    nt = int(np.floor(centres[:, -1].min() / dt)) + 1
    if nt < 2:
        raise ValueError("Time sampling is too coarse for the model depth")
    time = np.arange(nt) * dt
    impedance = vp * rho
    ip = np.empty((grid.nx, nt), np.float32)
    levels = np.arange(int(layer.max()) + 2)
    picks = np.empty((len(levels), grid.nx), np.float32)
    for i, trace in enumerate(impedance):
        ip[i] = np.interp(time, centres[i], trace)
        # First crossing even when the trace intersects a reverse fault.
        boundaries = np.searchsorted(np.maximum.accumulate(layer[i]), levels)
        twt = np.r_[0, 2 * cumulative[i]].astype(np.float32)
        picks[:, i] = twt[boundaries]
    picks = np.interp(picks, time.astype(np.float32), np.arange(nt), left=np.nan, right=np.nan)
    return ip, picks.astype(np.float32)
