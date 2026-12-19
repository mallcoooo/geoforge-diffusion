"""Generate a single time-domain impedance section and matching horizon picks."""

import numpy as np

from .grid import Grid
from .petrophysics import simulate
from .rock_physics import elastic_fields, time_section
from .stratigraphy import choose_style, framework, interpolate_rgt, lithology
from .structure import deform, history


def generate(config: dict, seed: int, style: str = "mixed") -> tuple[dict, dict]:
    """Return two float32 training arrays and the realization metadata.

    ip[trace, time] is in 10^6 kg m^-2 s^-1. Horizon picks [horizon, trace]
    are fractional, zero-based time indices with NaNs outside the common window.

    The revised model omits the optional geobodies and extra depth modifiers
    used in some historical realizations. The archived samples retain their
    original values.
    """
    grid = Grid(**config["grid"])
    strat = config["stratigraphy"]
    rng = np.random.default_rng(seed)
    requested_style = style
    style = choose_style(strat, rng, requested_style)
    rules = config["structure"]
    if style == "clinoform":
        rules = rules | config["clinoform_structure"]

    # Plan the deformation first so the depositional grid has enough padding.
    padded, window, events = history(grid, rules, np.random.default_rng(seed + 20_000))

    # 1. Depositional framework, RGT and lithology.
    horizons, boundary, clino = framework(padded, window, strat, style, rng)
    states = lithology(
        len(horizons) - 1, boundary, config["lithology"], np.random.default_rng(seed + 10_000)
    )
    rgt, layers = interpolate_rgt(horizons, padded.nz)

    # 2. Shared inverse mapping for the continuous and categorical fields.
    section = deform(grid, padded, window, events, rgt, layers, states, clino)

    # 3. Simulate in stratigraphic coordinates and back-map to depth.
    pet = simulate(section, grid, config["petrophysics"], np.random.default_rng(seed + 30_000))

    # 4. Rock physics and conversion to two-way travel time.
    vp, vs, rho = elastic_fields(pet, config["rock_physics"])
    if not np.all(np.isfinite(vp) & np.isfinite(rho) & (vp > vs) & (vs > 0) & (rho > 0)):
        raise ValueError("Invalid velocities or density")
    ip, picks = time_section(vp, rho, section.layer, grid, config["rock_physics"])
    if not (np.isfinite(ip).all() and ip.min() > 0 and np.isfinite(picks).any()):
        raise ValueError("Invalid impedance or no horizon picks")
    arrays = {"ip": ip, "horizon_surfaces_time_samples": picks}
    metadata = {
        "seed": seed,
        "requested_style": requested_style,
        "style": style,
        "layers": len(states),
        "faults": sum(name == "fault" for name, _ in events),
        "clinoform_fabric": clino is not None
        and config["petrophysics"]["clinoform_fabric_amplitude"] > 0,
        "sample_interval_s": config["rock_physics"]["sample_interval"],
    }
    return arrays, metadata
