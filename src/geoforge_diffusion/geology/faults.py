"""Finite dip-slip faults and their spatial arrangements (Eqs. 22–24)."""

from collections.abc import Mapping
from typing import Any

import numpy as np


def sample_faults(grid, config, rng):
    n = int(rng.integers(*config["fault_count_range"], endpoint=True))
    pattern = str(rng.choice(config["fault_pattern"]))
    if n == 0:
        return []
    prob = config["fault_style_probabilities"]

    def style_sampler():
        return str(rng.choice(list(prob), p=list(prob.values())))

    diagonal = np.hypot((grid.nx - 1) * grid.dx, (grid.nz - 1) * grid.dz)
    lengths = (0.25 * diagonal, 0.75 * diagonal)
    if pattern == "horst_and_graben":
        specs = _horst_and_graben(n, config, rng, lengths)
    else:
        draw = {
            "random": _random,
            "self_branching": _self_branching,
            "stair_case": _stair_case,
            "relay_ramp": _relay_ramp,
        }[pattern]
        specs = draw(n, config, rng, style_sampler, lengths)
    for f in specs:
        angle = np.deg2rad(f["dip_deg"])
        f["tx"] = float(f["dip_sign"] * np.cos(angle))
        f["tz"] = float(np.sin(angle))
        slip = f["throw_m"] / f["tz"]
        f["slip"] = slip if f["style"] == "normal" else -slip
    return specs


def undo_fault(x, z, grid, pad_x, pad_z, fault):
    """Move only the hanging wall. Slip tapers to zero at both fault tips."""
    dx = (x - (pad_x + fault["x0_frac"] * (grid.nx - 1))) * grid.dx
    dz = (z - (pad_z + fault["z0_frac"] * (grid.nz - 1))) * grid.dz
    tx, tz = fault["tx"], fault["tz"]
    normal = -tz * dx + tx * dz
    along = tx * dx + tz * dz
    half_length = max(fault["length_m"] / 2, 2 * max(grid.dx, grid.dz))
    u = np.abs(along) / half_length
    wall = (fault["dip_sign"] * normal < 0) & (u < 1)
    taper = 0.5 * (1 + np.cos(np.pi * u[wall]))
    x[wall] -= (fault["slip"] * tx / grid.dx) * taper
    z[wall] -= (fault["slip"] * tz / grid.dz) * taper


def _random(n_faults, config, rng, style_sampler, length_range_m) -> list[dict[str, Any]]:
    return [_fault_spec(config, rng, style_sampler(), length_range_m) for _ in range(n_faults)]


def _self_branching(n_faults, config, rng, style_sampler, length_range_m) -> list[dict[str, Any]]:
    n_faults = max(n_faults, 2)
    base = _fault_spec(config, rng, style_sampler(), length_range_m)
    specs = []
    for i in range(n_faults):
        offset = (i - 0.5 * (n_faults - 1)) * rng.uniform(0.035, 0.075)
        spec = dict(base)
        spec["x0_frac"] = _clip_fraction(base["x0_frac"] + offset)
        spec["z0_frac"] = _clip_fraction(base["z0_frac"] + rng.normal(0.0, 0.035))
        spec["dip_deg"] = np.clip(
            base["dip_deg"] + rng.normal(0.0, 4.0),
            *config["fault_dip_degrees_range"],
        )
        spec["length_m"] = base["length_m"] * rng.uniform(0.75, 1.05)
        spec["throw_m"] = _constrain_fault_throw_m(
            config, spec["length_m"], base["throw_m"] * rng.uniform(0.65, 1.05)
        )
        specs.append(spec)
    return specs


def _stair_case(n_faults, config, rng, style_sampler, length_range_m) -> list[dict[str, Any]]:
    n_faults = max(n_faults, 2)
    style = style_sampler()
    dip_sign = 1.0 if rng.random() < 0.5 else -1.0
    x0 = rng.uniform(0.22, 0.42)
    z0 = rng.uniform(0.25, 0.45)
    step_x = rng.uniform(0.08, 0.16)
    step_z = rng.uniform(0.05, 0.11)
    specs = []
    for i in range(n_faults):
        spec = _fault_spec(config, rng, style, length_range_m)
        spec["dip_sign"] = dip_sign
        spec["x0_frac"] = _clip_fraction(x0 + i * step_x)
        spec["z0_frac"] = _clip_fraction(z0 + i * step_z)
        spec["throw_m"] = _constrain_fault_throw_m(
            config,
            spec["length_m"],
            spec["throw_m"] * (0.85 + 0.25 * i / max(n_faults - 1, 1)),
        )
        specs.append(spec)
    return specs


def _relay_ramp(n_faults, config, rng, style_sampler, length_range_m) -> list[dict[str, Any]]:
    n_faults = max(n_faults, 2)
    style = style_sampler()
    dip_sign = 1.0 if rng.random() < 0.5 else -1.0
    center_z = rng.uniform(0.35, 0.65)
    spacing = rng.uniform(0.10, 0.18)
    first_x = rng.uniform(0.25, 0.45)
    specs = []
    for i in range(n_faults):
        spec = _fault_spec(config, rng, style, length_range_m)
        spec["dip_sign"] = dip_sign
        spec["x0_frac"] = _clip_fraction(first_x + i * spacing)
        spec["z0_frac"] = _clip_fraction(center_z + rng.normal(0.0, 0.04))
        spec["length_m"] *= rng.uniform(0.75, 1.10)
        spec["throw_m"] = _constrain_fault_throw_m(
            config, spec["length_m"], spec["throw_m"] * rng.uniform(0.60, 0.95)
        )
        specs.append(spec)
    return specs


def _horst_and_graben(n_faults, config, rng, length_range_m) -> list[dict[str, Any]]:
    n_faults = max(n_faults, 2)
    xs = np.linspace(rng.uniform(0.25, 0.35), rng.uniform(0.65, 0.78), n_faults)
    center_z = rng.uniform(0.35, 0.65)
    first_sign = 1.0 if rng.random() < 0.5 else -1.0
    specs = []
    for i, x0 in enumerate(xs):
        spec = _fault_spec(config, rng, "normal", length_range_m)
        spec["dip_sign"] = first_sign if i % 2 == 0 else -first_sign
        spec["x0_frac"] = _clip_fraction(float(x0 + rng.normal(0.0, 0.015)))
        spec["z0_frac"] = _clip_fraction(center_z + rng.normal(0.0, 0.035))
        spec["throw_m"] = _constrain_fault_throw_m(
            config, spec["length_m"], spec["throw_m"] * rng.uniform(0.75, 1.10)
        )
        specs.append(spec)
    return specs


def _fault_spec(config, rng, style: str, length_range_m: tuple[float, float]) -> dict[str, Any]:
    length_m = float(rng.uniform(*length_range_m))
    throw_m = rng.uniform(*_fault_throw_bounds_m(config, length_m))
    return {
        "style": style,
        "throw_m": throw_m,
        "dip_deg": float(rng.uniform(*config["fault_dip_degrees_range"])),
        "dip_sign": 1.0 if rng.random() < 0.5 else -1.0,
        "x0_frac": float(rng.uniform(*config["fault_center_x_fraction_range"])),
        "z0_frac": float(rng.uniform(*config["fault_center_z_fraction_range"])),
        "length_m": length_m,
    }


def _constrain_fault_throw_m(config: Mapping[str, Any], length_m: float, throw_m: float) -> float:
    lo, hi = _fault_throw_bounds_m(config, length_m)
    return float(np.clip(float(throw_m), lo, hi))


def _fault_throw_bounds_m(config: Mapping[str, Any], length_m: float) -> tuple[float, float]:
    throw_lo, throw_hi = config["fault_throw_range_m"]
    lo, hi = min(throw_lo, throw_hi), max(throw_lo, throw_hi)

    ratio_lo, ratio_hi = config["fault_displacement_length_ratio_range"]
    scaled_lo = max(0.0, min(ratio_lo, ratio_hi)) * float(length_m)
    scaled_hi = max(0.0, max(ratio_lo, ratio_hi)) * float(length_m)
    constrained_lo = max(lo, scaled_lo)
    constrained_hi = min(hi, scaled_hi)
    if constrained_lo <= constrained_hi:
        return constrained_lo, constrained_hi

    target = float(np.clip(0.5 * (scaled_lo + scaled_hi), lo, hi))
    return target, target


def _clip_fraction(value: float) -> float:
    return float(np.clip(value, 0.05, 0.95))
