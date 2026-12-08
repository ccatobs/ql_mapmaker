import unittest

import numpy as np

from ccat_mapmaker.mapmaker.point_source import fit_point_source


class PointSourceTests(unittest.TestCase):
    def setUp(self):
        self.ra_edges = 140 + np.arange(82) / 240
        self.dec_edges = 30 + np.arange(82) / 240
        ra = (self.ra_edges[:-1] + self.ra_edges[1:]) / 2
        dec = (self.dec_edges[:-1] + self.dec_edges[1:]) / 2
        self.ra0 = ra[40] + 0.0004
        self.dec0 = dec[40] - 0.0003
        x, y = np.meshgrid((ra - self.ra0) * np.cos(np.deg2rad(dec[40])) * 60,
                           (dec - self.dec0) * 60)
        angle = np.deg2rad(35)
        u = np.cos(angle) * x + np.sin(angle) * y
        v = -np.sin(angle) * x + np.cos(angle) * y
        self.image = 2 + 10 * np.exp(-0.5 * ((u / 0.6) ** 2 + (v / 0.35) ** 2))
        self.hits = np.ones_like(self.image)

    def test_recovers_elliptical_beam_and_angular_area_with_missing_pixels(self):
        self.hits[38, 38] = 0
        self.image[38, 38] = 1e9
        result = fit_point_source(self.image, self.hits, self.ra_edges, self.dec_edges)
        self.assertEqual(result["status"], "ok", result)
        self.assertAlmostEqual(result["ra_deg"], self.ra0, places=5)
        self.assertAlmostEqual(result["dec_deg"], self.dec0, places=5)
        self.assertAlmostEqual(result["fwhm_major_arcsec"], 2.35482 * 0.6 * 60, places=2)
        self.assertAlmostEqual(result["fwhm_minor_arcsec"], 2.35482 * 0.35 * 60, places=2)
        self.assertAlmostEqual(result["position_angle_deg"], 35, places=2)
        self.assertAlmostEqual(result["solid_angle_sr"],
                               2 * np.pi * 0.6 * 0.35 * (np.pi / 10800) ** 2,
                               delta=1e-12)

    def test_rejects_empty_edge_and_unresolved_candidates(self):
        empty = fit_point_source(self.image, np.zeros_like(self.hits),
                                 self.ra_edges, self.dec_edges)
        self.assertEqual(empty["status"], "failed")
        self.image[0, 0] = 1e10
        edge = fit_point_source(self.image, self.hits, self.ra_edges, self.dec_edges)
        self.assertIn("edge", edge["reason"])
        self.image[:] = 0
        self.image[40, 40] = 10
        unresolved = fit_point_source(self.image, self.hits, self.ra_edges, self.dec_edges)
        self.assertEqual(unresolved["status"], "failed")

    def test_circular_beam_has_undefined_position_angle(self):
        ra = (self.ra_edges[:-1] + self.ra_edges[1:]) / 2
        dec = (self.dec_edges[:-1] + self.dec_edges[1:]) / 2
        x, y = np.meshgrid((ra - self.ra0) * np.cos(np.deg2rad(dec[40])) * 60,
                           (dec - self.dec0) * 60)
        image = 2 + 10 * np.exp(-0.5 * (x * x + y * y) / 0.5 ** 2)
        result = fit_point_source(image, self.hits, self.ra_edges, self.dec_edges)
        self.assertEqual(result["status"], "ok", result)
        self.assertIsNone(result["position_angle_deg"])
        self.assertAlmostEqual(result["fwhm_major_arcsec"], 2.35482 * 0.5 * 60, places=2)

    def test_invalid_configuration_raises(self):
        with self.assertRaises(ValueError):
            fit_point_source(self.image, self.hits, self.ra_edges, self.dec_edges,
                             radius_arcmin=-1)

    def test_rejects_noise_peak_with_high_residual(self):
        noise = np.random.default_rng(42).normal(size=self.image.shape)
        result = fit_point_source(noise, self.hits, self.ra_edges, self.dec_edges,
                                  min_snr=8)
        self.assertEqual(result["status"], "failed")
