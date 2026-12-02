"""Unit tests for geotagging (HFOV + 3D fixed-mount attitude) and mapping fixes."""
from __future__ import annotations

import base64
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "mapping"))

from constructs.geotagging import (
    DEFAULT_HFOV_DEG,
    geotag_candidate,
    geotag_pixel,
    get_default_gimbal_mode,
    get_default_hfov_deg,
)
from constructs.image_types import Base64Image, CandidateImage, GeoLocation, ImageMeta, LabelTypes
import main_gps_sift as mgs
import stitcher


def _dummy_b64_jpeg(w: int = 200, h: int = 160) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 140, 100)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestGeotaggingAndMappingFixes(unittest.TestCase):
    def test_nadir_center_pixel_returns_origin(self):
        origin = GeoLocation(lat=42.6533, lon=-76.7975, alt=53.0)
        res = geotag_pixel(origin, heading_deg=123.0, px=500.0, py=400.0, image_width=1000.0, image_height=800.0, hfov_deg=46.0)
        self.assertAlmostEqual(res.lat, origin.lat, places=7)
        self.assertAlmostEqual(res.lon, origin.lon, places=7)

    def test_3d_pitch_shifts_north_when_heading_north(self):
        origin = GeoLocation(lat=42.6533, lon=-76.7975, alt=100.0)
        res = geotag_pixel(
            origin, heading_deg=0.0, px=500.0, py=500.0,
            image_width=1000.0, image_height=1000.0, hfov_deg=61.0,
            pitch_deg=10.0, roll_deg=0.0, use_attitude=True,
        )
        # Positive nose-up pitch shifts optical axis forward (North when heading=0) by alt * tan(10 deg) ~= 17.63 m
        dist_m = origin.distance_to(res)
        self.assertGreater(res.lat, origin.lat)
        self.assertAlmostEqual(dist_m, 100.0 * math.tan(math.radians(10.0)), delta=0.3)

    def test_3d_roll_shifts_west_when_heading_north_and_damping_scales(self):
        origin = GeoLocation(lat=42.6533, lon=-76.7975, alt=100.0)
        full = geotag_pixel(
            origin, heading_deg=0.0, px=500.0, py=500.0,
            image_width=1000.0, image_height=1000.0, hfov_deg=61.0,
            pitch_deg=0.0, roll_deg=10.0, use_attitude=True, attitude_damping=1.0,
        )
        half = geotag_pixel(
            origin, heading_deg=0.0, px=500.0, py=500.0,
            image_width=1000.0, image_height=1000.0, hfov_deg=61.0,
            pitch_deg=0.0, roll_deg=10.0, use_attitude=True, attitude_damping=0.5,
        )
        self.assertLess(full.lon, origin.lon)
        self.assertLess(origin.distance_to(half), origin.distance_to(full))

    def test_candidate_respects_env_hfov_and_gimbal_mode(self):
        origin = GeoLocation(lat=42.6533, lon=-76.7975, alt=60.0)
        meta = ImageMeta(location=origin, heading=0.0, gimbal_pitch=12.0, gimbal_roll=-5.0)
        src = Base64Image(id=1, base64_image=_dummy_b64_jpeg(200, 200), meta=meta)
        cand = CandidateImage(bbox=[90, 90, 110, 110], score=0.9, source=src, label=LabelTypes.MANNEQUIN)

        with mock.patch.dict(os.environ, {"CAMERA_HFOV_DEG": "46", "GIMBAL_MODE": "nadir"}):
            self.assertEqual(get_default_hfov_deg(), 46.0)
            self.assertEqual(get_default_gimbal_mode(), "nadir")
            geo_nadir = geotag_candidate(cand)
            self.assertIsNotNone(geo_nadir)
            self.assertLess(origin.distance_to(geo_nadir), 0.1)

        with mock.patch.dict(os.environ, {"CAMERA_HFOV_DEG": "61", "GIMBAL_MODE": "fixed"}):
            self.assertEqual(get_default_gimbal_mode(), "fixed")
            geo_fixed = geotag_candidate(cand)
            self.assertIsNotNone(geo_fixed)
            self.assertGreater(origin.distance_to(geo_fixed), 10.0)

    def test_estimate_ppm_not_inflated_by_diagonal_rotation(self):
        img = np.zeros((800, 1000, 3), dtype=np.uint8)
        ppm_0 = mgs._estimate_ppm(img, altitude=50.0, hfov_deg=46.0, pre_rot_width=img.shape[1])
        rot45 = mgs._rotate_image(img, 45.0)
        ppm_45 = mgs._estimate_ppm(rot45, altitude=50.0, hfov_deg=46.0, pre_rot_width=img.shape[1])
        self.assertAlmostEqual(ppm_0, ppm_45, places=6)

    def test_read_csv_backward_compatible_and_with_pitch_roll(self):
        with tempfile.TemporaryDirectory() as td:
            p5 = Path(td) / "old.csv"
            p5.write_text(
                "Image,Latitude,Longitude,Altitude,Degrees_Clockwise_from_North\n"
                "a.jpg,42.65,-76.79,50.0,180.0\n",
                encoding="utf-8",
            )
            m5 = mgs._read_csv(str(p5))
            self.assertEqual(m5["a.jpg"], (42.65, -76.79, 50.0, 180.0, 0.0, 0.0))

            p7 = Path(td) / "new.csv"
            p7.write_text(
                "Image,Latitude,Longitude,Altitude,Degrees_Clockwise_from_North,Pitch,Roll\n"
                "b.jpg,42.65,-76.79,50.0,90.0,-4.5,7.2\n",
                encoding="utf-8",
            )
            m7 = mgs._read_csv(str(p7))
            self.assertEqual(m7["b.jpg"], (42.65, -76.79, 50.0, 90.0, -4.5, 7.2))

    def test_global_pose_refinement_eliminates_chain_hinge_drift(self):
        # Build a synthetic 12-image chain flying South then North with a 2 deg/step rotational bias
        n = 12
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        images = [img] * n
        ppm = 10.0
        ref_lat, ref_lon = 42.6533, -76.7975
        R = 6378137.0
        # Two parallel legs 15 m apart: 0..5 going South (10 m/step), 6..11 going North (10 m/step)
        coords = []
        for i in range(6):
            lat = ref_lat - math.degrees((i * 10.0) / R)
            coords.append((lat, ref_lon))
        for i in range(6):
            lat = ref_lat - math.degrees(((5 - i) * 10.0) / R)
            lon = ref_lon - math.degrees(15.0 / (R * math.cos(math.radians(ref_lat))))
            coords.append((lat, lon))

        # Construct drifted chain H_i (each hop introduces +2.5 deg bias -> 27.5 deg drift at end!)
        placed_indices = list(range(n))
        placed_info = {0: {"H": np.eye(3, dtype=np.float64)}}
        links = []
        bias = math.radians(2.5)
        cb, sb = math.cos(bias), math.sin(bias)
        for i in range(1, n):
            dx, dy = stitcher._get_gps_pixel_delta(coords[i - 1], coords[i], ref_lat, ppm)
            H_rel = np.array([[cb, -sb, dx], [sb, cb, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
            placed_info[i] = {"H": placed_info[i - 1]["H"].dot(H_rel)}
            links.append((i, i - 1, H_rel, 150))

        # Measure drift of last image before refinement
        c_local = np.float32([[[100.0, 100.0]]])
        dx_end, dy_end = stitcher._get_gps_pixel_delta(coords[0], coords[-1], ref_lat, ppm)
        gps_end = np.array([100.0 + dx_end, 100.0 + dy_end])
        before_c = cv2.perspectiveTransform(c_local, placed_info[n - 1]["H"])[0][0]
        err_before = float(np.linalg.norm(before_c - gps_end))

        stitcher._refine_poses_global(images, placed_indices, placed_info, links, coords, ref_lat, ppm)

        after_c = cv2.perspectiveTransform(c_local, placed_info[n - 1]["H"])[0][0]
        err_after = float(np.linalg.norm(after_c - gps_end))
        self.assertGreater(err_before, 70.0)
        # Soft GPS anchor alone halves open-chain drift without distorting local SIFT seams
        self.assertLess(err_after, err_before * 0.55)

    def test_cropped_laplacian_blend_produces_valid_seamless_canvas(self):
        # Non-multiple-of-16 overlapping tiles to test edge clamping & alignment
        rng = np.random.default_rng(42)
        base = rng.integers(60, 180, size=(205, 311, 3), dtype=np.uint8)
        im1 = base[:, :210].copy()
        im2 = base[:, 100:].copy()
        placed_indices = [0, 1]
        placed_info = {
            0: {"H": np.eye(3, dtype=np.float64)},
            1: {"H": np.array([[1.0, 0.0, 100.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)},
        }
        canvas = stitcher._assemble_blended_map([im1, im2], placed_indices, placed_info)
        self.assertEqual(canvas.shape[:2], (205, 311))
        # Seam region should match the original smooth texture closely
        diff = float(np.mean(np.abs(canvas[20:-20, 20:-20].astype(np.float32) - base[20:-20, 20:-20].astype(np.float32))))
        self.assertLess(diff, 12.0)

    def test_scale_consistent_pose_refinement_suppresses_scale_creep(self):
        # 10-image chain where each hop has a +2.5% scale creep (~1.25x by end if unconstrained)
        n = 10
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        images = [img] * n
        ppm = 10.0
        ref_lat, ref_lon = 42.6533, -76.7975
        R = 6378137.0
        coords = [(ref_lat - math.degrees((i * 10.0) / R), ref_lon) for i in range(n)]

        placed_indices = list(range(n))
        placed_info = {0: {"H": np.eye(3, dtype=np.float64)}}
        links = []
        s_step = 1.025
        for i in range(1, n):
            dx, dy = stitcher._get_gps_pixel_delta(coords[i - 1], coords[i], ref_lat, ppm)
            H_rel = np.array([[s_step, 0.0, dx], [0.0, s_step, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
            placed_info[i] = {"H": placed_info[i - 1]["H"].dot(H_rel)}
            links.append((i, i - 1, H_rel, 120))

        before_scales = [math.hypot(placed_info[i]["H"][0, 0], placed_info[i]["H"][1, 0]) for i in range(n)]
        stitcher._refine_poses_global(images, placed_indices, placed_info, links, coords, ref_lat, ppm, gps_weight=1.5)
        after_scales = [math.hypot(placed_info[i]["H"][0, 0], placed_info[i]["H"][1, 0]) for i in range(n)]

        spread_before = max(before_scales) / min(before_scales)
        spread_after = max(after_scales) / min(after_scales)
        self.assertGreater(spread_before, 1.20)
        self.assertLess(spread_after, spread_before * 0.90)

    def test_two_stream_preprocess_and_render_images_output_natural_rgb(self):
        # Verify _preprocess_one returns aligned CLAHE match_img and untouched natural render_img,
        # and stitch_geolocated_images blends from render_images rather than CLAHE match_images.
        rng = np.random.default_rng(7)
        base_nat = np.full((300, 420, 3), (40, 110, 60), dtype=np.uint8)
        # Add subtle texture so SIFT/matching works cleanly
        noise = rng.integers(-15, 16, size=(300, 420, 3), dtype=np.int16)
        base_nat = np.clip(base_nat.astype(np.int16) + noise, 20, 235).astype(np.uint8)

        with tempfile.TemporaryDirectory() as td:
            p0 = Path(td) / "img0.jpg"
            cv2.imwrite(str(p0), base_nat[:, :260])
            name, match_im, render_im, coord, ppm_v, err = mgs._preprocess_one(
                ("img0.jpg", str(p0), 42.6533, -76.7975, 100.0, 0.0, 0.0, 0.0, 46.0, "nadir", 1.0)
            )
            self.assertIsNone(err)
            self.assertEqual(match_im.shape, render_im.shape)
            # CLAHE darkens/shifts L channel (x0.75) vs natural RGB
            self.assertGreater(float(np.mean(np.abs(match_im.astype(np.float32) - render_im.astype(np.float32)))), 5.0)

        # Single-tile two-stream check through stitch_geolocated_images:
        # Match stream is bright gray (200), render stream is natural green (40, 140, 50)
        match_tile = np.full((180, 180, 3), 200, dtype=np.uint8)
        render_tile = np.full((180, 180, 3), (40, 140, 50), dtype=np.uint8)
        canvas, placed, _ = stitcher.stitch_geolocated_images(
            [match_tile], [(42.6533, -76.7975)], ppm=20.0, render_images=[render_tile]
        )
        self.assertEqual(placed, [0])
        center_bgr = canvas[90, 90]
        # Output center must reflect natural green render_tile, NOT gray match_tile!
        self.assertGreater(int(center_bgr[1]) - int(center_bgr[0]), 60)
        self.assertLess(abs(int(center_bgr[1]) - 140), 10)


if __name__ == "__main__":
    unittest.main()
