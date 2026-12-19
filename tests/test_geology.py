"""Run with python -m unittest discover -s tests after installing the package."""

import unittest
from pathlib import Path

import numpy as np

from geoforge_diffusion.geology import generate
from geoforge_diffusion.geology.faults import undo_fault
from geoforge_diffusion.geology.grid import Grid
from geoforge_diffusion.geology.petrophysics import _first_crossing, _latent_fields
from geoforge_diffusion.geology.rock_physics import time_section
from geoforge_diffusion.geology.stratigraphy import interpolate_rgt, lithology
from geoforge_diffusion.utils.io import read_yaml


class GeologyTests(unittest.TestCase):
    def setUp(self):
        self.config = read_yaml(Path(__file__).parents[1] / "configs/geology.yaml")
        self.config["grid"] = dict(nx=128, nz=128, dx=50.0, dz=8.0)

    def test_three_architectures(self):
        for style in ("layered", "unconformity", "clinoform"):
            with self.subTest(style=style):
                arrays, info = generate(self.config, 33, style)
                ip = arrays["ip"]
                picks = arrays["horizon_surfaces_time_samples"]
                self.assertEqual(info["style"], style)
                self.assertEqual(info["clinoform_fabric"], style == "clinoform")
                self.assertEqual(ip.dtype, np.float32)
                self.assertEqual(picks.dtype, np.float32)
                self.assertEqual(ip.shape[0], 128)
                self.assertEqual(picks.shape[1], 128)
                self.assertTrue(np.isfinite(ip).all() and ip.min() > 0 and ip.std() > 0)
                self.assertGreater(np.isfinite(picks[1:]).sum(), 0)
                self.assertTrue(np.nanmin(picks) >= 0 and np.nanmax(picks) <= ip.shape[1] - 1)
                self.assertGreaterEqual(np.nanmin(np.diff(picks, axis=0)), 0)

    def test_reproducible_mixed_sample(self):
        first, info = generate(self.config, 33)
        again, _ = generate(self.config, info["seed"], info["requested_style"])
        for key in first:
            np.testing.assert_array_equal(first[key], again[key])

    def test_erosion_skips_missing_layer_and_restarts_lithology(self):
        horizons = np.array([[0, 0], [2, 2], [2, 4], [6, 6]])
        rgt, layers = interpolate_rgt(horizons, 6)
        self.assertTrue((np.diff(rgt, axis=1) > 0).all())
        np.testing.assert_array_equal(layers[0], [0, 0, 2, 2, 2, 2])
        cfg = dict(initial=[1, 0, 0, 0], transition=[[0, 1, 0, 0]] * 4)
        ids = lithology(5, 3, cfg, np.random.default_rng(42))
        np.testing.assert_array_equal(ids, [0, 1, 1, 0, 1])

    def test_fault_polarity_and_finite_slip(self):
        grid = Grid(11, 11, 1.0, 1.0)
        # A vertical fault at x=5. Check footwall, hanging wall and the tip.
        for slip in (1.0, -1.0):
            fault = dict(x0_frac=0.5, z0_frac=0.5, tx=0, tz=1, dip_sign=1, length_m=4, slip=slip)
            x, z = np.indices((11, 11), dtype=float)
            undo_fault(x, z, grid, 0, 0, fault)
            self.assertEqual(z[4, 5], 5)
            self.assertEqual(z[6, 5], 5 - slip)
            self.assertEqual(z[6, 7], 7)

    def test_vertical_recursion_stops_at_layer_boundaries(self):
        cfg = self.config["petrophysics"]
        x = np.arange(16) * 75.0
        layer = np.array([0, 0, 1, 1])
        a = _latent_fields(x, layer, cfg, np.random.default_rng(42))
        b = _latent_fields(x, layer, dict(cfg, rgt_persistence=0), np.random.default_rng(42))
        np.testing.assert_array_equal(a[:, 2], b[:, 2])
        self.assertFalse(np.array_equal(a[:, 1], b[:, 1]))

    def test_repeated_strata_use_first_crossing(self):
        trace = np.array([0.0, 0.4, 0.2, 0.3, 0.7])
        depths = _first_crossing(trace, np.arange(5), np.array([0.2, 0.4, 0.5]))
        np.testing.assert_allclose(depths, [0.5, 1.0, 3.5])

    def test_constant_velocity_time_mapping(self):
        grid = Grid(3, 12, 12.5, 4.0)
        vp = np.full((3, 12), 2.0, dtype=np.float32)
        layers = np.broadcast_to(np.arange(12) // 4, vp.shape)
        ip, picks = time_section(vp, vp + 0.5, layers, grid, self.config["rock_physics"])
        np.testing.assert_allclose(ip, 5.0)
        # A 16 m interval at 2 km/s takes 16 ms two-way, or eight samples.
        np.testing.assert_allclose(picks[:3, 0], [0, 8, 16])
        self.assertTrue(np.isnan(picks[-1]).all())
