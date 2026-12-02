#!/usr/bin/env python3
"""
GPS + SIFT + Laplacian Pyramid Blending Pipeline

Stitches drone images using:
1. GPS coordinates (from CSV telemetry) for initial image placement
2. SIFT feature matching with RANSAC for visual alignment and pose refinement
3. Voronoi seam finding + Laplacian pyramid blending for seamless output

Usage:
    python main_gps_sift.py <image_folder> [--csv metadata.csv] [--output outputs]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _configure_opencv_threads() -> int:
    """Use 1 thread on macOS (OpenMP safety) and up to 4 threads on Windows/Linux."""
    env_threads = os.environ.get("OPENCV_NUM_THREADS") or os.environ.get("STITCHER_CV_THREADS")
    if env_threads:
        try:
            n = max(1, int(env_threads))
            cv2.setNumThreads(n)
            return n
        except ValueError:
            pass
    if sys.platform == "darwin":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        cv2.setNumThreads(1)
        return 1
    n = max(1, min(4, os.cpu_count() or 4))
    cv2.setNumThreads(n)
    return n


_configure_opencv_threads()
cv2.ocl.setUseOpenCL(False)

sys.path.insert(0, str(Path(__file__).parent))

from stitcher import stitch_geolocated_images
from dji_dataextraction import process_folder as dji_process_folder, write_metadata_to_csv

REFERENCE_ALTITUDE = 100.0  # meters -- altitude-normalization baseline
CSV_MIN_ALTITUDE_FT = 75.0
PROCESSED_IMAGE_MAX_DIM = 1200
PREPROCESS_MAX_WORKERS = max(1, min(8, os.cpu_count() or 4))
CAMERA_HFOV_DEG = 86.0
DEFAULT_GIMBAL_MODE = "nadir"


def _resolve_hfov_deg(hfov_deg: Optional[float] = None) -> float:
    """Resolve HFOV: explicit arg > env CAMERA_HFOV_DEG > module CAMERA_HFOV_DEG."""
    if hfov_deg is not None and np.isfinite(hfov_deg) and 0.0 < float(hfov_deg) < 180.0:
        return float(hfov_deg)
    raw = os.environ.get("CAMERA_HFOV_DEG")
    if raw:
        try:
            val = float(raw)
            if np.isfinite(val) and 0.0 < val < 180.0:
                return val
        except ValueError:
            pass
    return float(CAMERA_HFOV_DEG)


def _resolve_gimbal_mode(gimbal_mode: Optional[str] = None) -> str:
    mode = (gimbal_mode or os.environ.get("GIMBAL_MODE", DEFAULT_GIMBAL_MODE)).strip().lower()
    return "fixed" if mode == "fixed" else "nadir"


def _resolve_attitude_damping(damping: Optional[float] = None) -> float:
    if damping is not None and np.isfinite(damping):
        return max(0.0, min(1.0, float(damping)))
    raw = os.environ.get("GIMBAL_ATTITUDE_DAMPING")
    if raw:
        try:
            val = float(raw)
            if np.isfinite(val):
                return max(0.0, min(1.0, val))
        except ValueError:
            pass
    return 1.0


def _resolve_gps_weight(gps_weight: Optional[float] = None) -> Optional[float]:
    """Resolve optional GPS refinement weight: explicit arg > env STITCHER_GPS_WEIGHT > stitcher default."""
    if gps_weight is not None and np.isfinite(gps_weight) and float(gps_weight) >= 0.0:
        return float(gps_weight)
    raw = os.environ.get("STITCHER_GPS_WEIGHT")
    if raw:
        try:
            val = float(raw)
            if np.isfinite(val) and val >= 0.0:
                return val
        except ValueError:
            pass
    return None


def _project_center_with_attitude(
    lat: float,
    lon: float,
    alt: float,
    heading_deg: float,
    pitch_deg: float,
    roll_deg: float,
    damping: float = 1.0,
) -> Tuple[float, float]:
    """Shift (lat, lon) to the camera's ground look-point for a fixed-mount drone."""
    if alt <= 0.0 or (abs(pitch_deg) < 1e-6 and abs(roll_deg) < 1e-6):
        return lat, lon
    damp = max(0.0, min(1.0, float(damping)))
    r = math.radians(damp * float(roll_deg))
    p = math.radians(damp * float(pitch_deg))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    # Optical axis in body NED is (0, 0, 1); apply R_y(pitch) @ R_x(roll)
    y1 = -sr
    z1 = cr
    x2 = sp * z1
    y2 = y1
    z2 = cp * z1
    if z2 <= 1e-3:
        return lat, lon
    yaw = math.radians(float(heading_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)
    north_m = (cy * x2 - sy * y2) * (float(alt) / z2)
    east_m = (sy * x2 + cy * y2) * (float(alt) / z2)
    earth_r = 6371000.0
    dlat = math.degrees(north_m / earth_r)
    dlon = math.degrees(east_m / (earth_r * max(1e-6, math.cos(math.radians(lat)))))
    return lat + dlat, lon + dlon


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def _read_csv(csv_path: str) -> Dict[str, Tuple[float, float, float, float, float, float]]:
    """Read metadata CSV -> {image_name: (lat, lon, alt, heading_deg, pitch_deg, roll_deg)}."""
    metadata: Dict[str, Tuple[float, float, float, float, float, float]] = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["Image"]
            lat = float(row["Latitude"])
            lon = float(row["Longitude"])
            alt = float(row["Altitude"])
            heading = float(row["Degrees_Clockwise_from_North"])
            pitch_raw = row.get("Pitch") or row.get("GimbalPitch") or "0.0"
            roll_raw = row.get("Roll") or row.get("GimbalRoll") or "0.0"
            try:
                pitch = float(pitch_raw)
            except (TypeError, ValueError):
                pitch = 0.0
            try:
                roll = float(roll_raw)
            except (TypeError, ValueError):
                roll = 0.0
            metadata[name] = (lat, lon, alt, heading, pitch, roll)
    return metadata


def _filter_valid_metadata(
    metadata: Dict[str, Tuple[float, float, float, float, float, float]],
    min_altitude_m: float,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Tuple[float, float, float, float, float, float]]:
    """
    Keep only rows with finite telemetry and altitude above threshold.
    """
    kept: Dict[str, Tuple[float, float, float, float, float, float]] = {}
    dropped_invalid = 0
    dropped_low_alt = 0

    for name, row in metadata.items():
        lat, lon, alt, heading = row[:4]
        pitch = row[4] if len(row) > 4 else 0.0
        roll = row[5] if len(row) > 5 else 0.0
        if not (
            np.isfinite(lat)
            and np.isfinite(lon)
            and np.isfinite(alt)
            and np.isfinite(heading)
        ):
            dropped_invalid += 1
            continue
        if float(alt) < float(min_altitude_m):
            dropped_low_alt += 1
            continue
        if not np.isfinite(pitch):
            pitch = 0.0
        if not np.isfinite(roll):
            roll = 0.0
        kept[name] = (lat, lon, alt, heading, pitch, roll)

    if logger is not None:
        logger.info(
            "Metadata validation: kept %d/%d rows (dropped %d invalid, %d below %.1fft)",
            len(kept),
            len(metadata),
            dropped_invalid,
            dropped_low_alt,
            min_altitude_m / 0.3048,
        )
    return kept


def _default_csv_path(image_folder: Path) -> Path:
    """Return a local-hawk-owned CSV cache path for this image folder."""
    mapping_dir = Path(__file__).parent
    csv_dir = mapping_dir / "generated_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    pictureset = re.sub(r"[^a-z0-9]+", "-", image_folder.name.lower()).strip("-") or "images"
    folder_key = hashlib.sha1(
        str(image_folder.resolve()).encode("utf-8")
    ).hexdigest()[:10]
    return csv_dir / f"{pictureset}_{folder_key}.csv"


def _rotate_image(image: np.ndarray, heading_deg: float) -> np.ndarray:
    """Rotate image so North is up (heading_deg is clockwise from North)."""
    angle = -heading_deg
    if angle == 0:
        return image
    rows, cols = image.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_cols = int(rows * sin + cols * cos)
    new_rows = int(rows * cos + cols * sin)
    M[0, 2] += new_cols / 2 - cols / 2
    M[1, 2] += new_rows / 2 - rows / 2
    return cv2.warpAffine(image, M, (new_cols, new_rows))


def _resize_image(image: np.ndarray, altitude: float) -> np.ndarray:
    """Scale by altitude, then cap dimensions to keep matching/warping bounded."""
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return image

    altitude_factor = 1.0
    if altitude is not None and np.isfinite(altitude) and altitude > 0:
        altitude_factor = altitude / REFERENCE_ALTITUDE

    max_dim_factor = PROCESSED_IMAGE_MAX_DIM / float(max(h, w))
    factor = min(altitude_factor, max_dim_factor)
    if not np.isfinite(factor) or factor <= 0 or abs(factor - 1.0) < 1e-3:
        return image
    interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=interpolation)


def _estimate_ppm(
    image: np.ndarray,
    altitude: float,
    hfov_deg: Optional[float] = None,
    pre_rot_width: Optional[int] = None,
) -> Optional[float]:
    """Estimate pixels-per-meter using pre-rotation image width and horizontal FOV."""
    if altitude is None or not np.isfinite(altitude) or altitude <= 0:
        return None
    eff_hfov = _resolve_hfov_deg(hfov_deg)
    ground_width_m = 2.0 * float(altitude) * np.tan(np.radians(eff_hfov / 2.0))
    if not np.isfinite(ground_width_m) or ground_width_m <= 0:
        return None
    width_px = float(pre_rot_width) if pre_rot_width is not None else float(image.shape[1])
    return float(width_px / ground_width_m)


def _normalize_image(image: np.ndarray) -> np.ndarray:
    """CLAHE on L channel (LAB) for visual brightness normalization before blending.
    _extract_one applies a separate CLAHE on grayscale for feature detection -- no conflict."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=6, tileGridSize=(4, 4))
    l = clahe.apply(l)
    l = cv2.multiply(l, 0.75)  # avoid oversharpening after CLAHE
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _preprocess_one(
    args: Tuple[str, str, float, float, float, float, float, float, float, str, float]
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[float, float]], Optional[float], Optional[str]]:
    """Load + preprocess a single image into two aligned streams:
    - match_img: CLAHE-enhanced for high-recall SIFT matching across smooth fields
    - render_img: untouched natural RGB for seamless photorealistic blending
    Worker-safe for process/thread pools.
    """
    name, image_path, lat, lon, alt, heading, pitch, roll, hfov_deg, gimbal_mode, damping = args
    raw = cv2.imread(image_path)
    if raw is None:
        return name, None, None, None, None, "read_failed"
    try:
        # Resize once on natural RGB, measure pre-rotation PPM, then create CLAHE copy
        render_img = _resize_image(raw, alt)
        pre_rot_width = render_img.shape[1]
        ppm_val = _estimate_ppm(render_img, alt, hfov_deg=hfov_deg, pre_rot_width=pre_rot_width)
        match_img = _normalize_image(render_img)
        render_img = _rotate_image(render_img, heading)
        match_img = _rotate_image(match_img, heading)
        if gimbal_mode == "fixed":
            lat, lon = _project_center_with_attitude(
                lat, lon, alt, heading, pitch, roll, damping=damping
            )
        return name, match_img, render_img, (lat, lon), ppm_val, None
    except Exception as exc:
        return name, None, None, None, None, f"preprocess_failed: {exc}"


class GpsSiftPipeline:
    """
    GPS-guided SIFT stitching pipeline with two-stream natural RGB rendering,
    per-channel exposure compensation, DP optimal seams, and 6-level Laplacian blending.

    Stages:
    1. Load images and CSV metadata (auto-extract from DJI XMP if CSV absent)
    2. Pre-process into two aligned streams: natural RGB (for rendering) +
       CLAHE-enhanced (for matching), resized by altitude and rotated north-up
    3. Stitch: GPS-guided SIFT matching + two-pass scale-consistent pose-graph
       refinement + per-channel RGB gain + DP optimal seams + 6-level blend
    4. Save timestamped output
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".dng"}

    def __init__(
        self,
        output_dir: Optional[str] = None,
        test_type: str = "gps_sift",
        verbose: bool = False,
        min_altitude: Optional[float] = None,
        require_telemetry: bool = True,
        hfov_deg: Optional[float] = None,
        gimbal_mode: Optional[str] = None,
        attitude_damping: Optional[float] = None,
        gps_weight: Optional[float] = None,
    ):
        self.output_dir = Path(output_dir) if output_dir else None
        self.test_type = test_type
        self.min_altitude = min_altitude
        self.require_telemetry = require_telemetry
        self.hfov_deg = hfov_deg
        self.gimbal_mode = gimbal_mode
        self.attitude_damping = attitude_damping
        self.gps_weight = gps_weight
        self.logger = logging.getLogger(self.__class__.__name__)

    def run(self, image_folder: str, csv_path: Optional[str] = None,
            progress_cb=None, preview_path=None) -> str:
        """
        Run the full GPS + SIFT + Laplacian pipeline.

        Args:
            image_folder: Folder containing drone images.
            csv_path: Path to telemetry CSV. If None, looks for
                      <image_folder>.csv; extracts from DJI XMP if missing.
            progress_cb: progress_cb(phase, done, total) - see
                      stitch_geolocated_images. None disables reporting.
            preview_path: where the running partial composite is written.
                      None disables previews.

        Returns:
            Path to the saved orthomosaic JPEG.
        """
        t0 = time.time()

        def _report(phase, done=None, total=None):
            if progress_cb is None:
                return
            try:
                progress_cb(phase, done, total)
            except Exception:
                pass

        _report("loading", None, None)
        folder = Path(image_folder)

        # --- Resolve / auto-generate CSV ---
        if csv_path is None:
            csv_path = str(_default_csv_path(folder))
        if not Path(csv_path).exists():
            csv_min_altitude_m = max(
                self.min_altitude if self.min_altitude is not None else 0.0,
                CSV_MIN_ALTITUDE_FT * 0.3048,
            )
            self.logger.info("CSV not found at %s — extracting from DJI metadata...", csv_path)
            rows, stats = dji_process_folder(
                str(folder),
                require_telemetry=self.require_telemetry,
                min_altitude_m=csv_min_altitude_m,
            )
            if not rows:
                raise RuntimeError("No telemetry found in image XMP/EXIF metadata")
            write_metadata_to_csv(rows, csv_path)
            self.logger.info(
                "Extracted %d rows → %s  (skipped: %d missing lat/lon, %d missing altitude, %d missing yaw, %d below %.1fft)",
                stats["rows_written"],
                csv_path,
                stats.get("missing_latlon", 0),
                stats.get("missing_altitude", 0),
                stats.get("missing_yaw", 0),
                stats.get("dropped_low_altitude", 0),
                CSV_MIN_ALTITUDE_FT,
            )

        enforced_min_altitude_m = max(
            self.min_altitude if self.min_altitude is not None else 0.0,
            CSV_MIN_ALTITUDE_FT * 0.3048,
        )

        # --- Load metadata ---
        metadata = _read_csv(csv_path)
        if not metadata:
            raise ValueError(f"No entries found in CSV: {csv_path}")

        metadata = _filter_valid_metadata(
            metadata,
            min_altitude_m=enforced_min_altitude_m,
            logger=self.logger,
        )
        if not metadata:
            raise ValueError(
                "No CSV rows remain after metadata/altitude validation "
                f"(required altitude >= {CSV_MIN_ALTITUDE_FT:.1f}ft)."
            )

        self.logger.info("Loaded metadata for %d images", len(metadata))

        # --- Load and pre-process images ---
        # Keep with_stitch_main ordering behavior: iterate files discovered from
        # the image folder and keep only those present in metadata.
        match_images: List[np.ndarray] = []
        render_images: List[np.ndarray] = []
        coordinates: List[Tuple[float, float]] = []
        skipped = 0

        eff_hfov = _resolve_hfov_deg(self.hfov_deg)
        eff_gimbal = _resolve_gimbal_mode(self.gimbal_mode)
        eff_damping = _resolve_attitude_damping(self.attitude_damping)
        eff_gps_weight = _resolve_gps_weight(self.gps_weight)
        self.logger.info(
            "Pipeline config: hfov=%.1f deg, gimbal=%s (damping=%.2f), gps_weight=%s",
            eff_hfov,
            eff_gimbal,
            eff_damping,
            f"{eff_gps_weight:.2f}" if eff_gps_weight is not None else "default",
        )

        # Preserve CSV order so image 0, GPS reference, and placement sequence
        # are deterministic across platforms and runs.
        image_files = [
            name for name in metadata
            if Path(name).suffix.lower() in self.IMAGE_EXTENSIONS
        ]
        preprocess_jobs = []
        for name in image_files:
            if name not in metadata:
                skipped += 1
                continue
            path = folder / name
            if not path.exists():
                skipped += 1
                continue
            lat, lon, alt, heading, pitch, roll = metadata[name]
            preprocess_jobs.append((
                name, str(path), lat, lon, alt, heading, pitch, roll,
                eff_hfov, eff_gimbal, eff_damping,
            ))

        if not preprocess_jobs:
            raise ValueError("No valid images found with matching metadata")

        # Use ThreadPoolExecutor on Windows and macOS (both default to 'spawn', where
        # re-importing cv2 per worker is slow and OpenMP/fork can conflict with PyTorch).
        # OpenCV releases the GIL during imread/CLAHE/resize/warpAffine, so threads
        # parallelize cleanly across CPU cores.
        use_process_pool = (
            len(preprocess_jobs) >= 8
            and threading.current_thread() is threading.main_thread()
            and sys.platform not in ("win32", "darwin")
        )
        if use_process_pool:
            executor_cls = ProcessPoolExecutor
            workers = min(PREPROCESS_MAX_WORKERS, len(preprocess_jobs))
            mode = "multiprocessing"
        else:
            executor_cls = ThreadPoolExecutor
            workers = min(PREPROCESS_MAX_WORKERS, len(preprocess_jobs))
            mode = "threaded"

        self.logger.info(
            "Pre-processing %d image(s) using %s (%d workers)",
            len(preprocess_jobs),
            mode,
            workers,
        )
        ppm_samples: List[float] = []
        loaded = 0
        _report("loading", 0, len(preprocess_jobs))
        with executor_cls(max_workers=workers) as executor:
            for name, match_img, render_img, coord, ppm_sample, error in executor.map(_preprocess_one, preprocess_jobs):
                loaded += 1
                _report("loading", loaded, len(preprocess_jobs))
                if match_img is None or render_img is None or coord is None:
                    skipped += 1
                    if error == "read_failed":
                        self.logger.warning("Failed to load %s — skipping", name)
                    else:
                        self.logger.warning("Failed to preprocess %s — skipping (%s)", name, error)
                    continue
                match_images.append(match_img)
                render_images.append(render_img)
                coordinates.append(coord)
                if ppm_sample is not None and np.isfinite(ppm_sample) and ppm_sample > 0:
                    ppm_samples.append(float(ppm_sample))

        if not match_images:
            raise ValueError("No valid images found with matching metadata")

        self.logger.info(
            "Loaded %d images (skipped %d) in %.1fs",
            len(match_images),
            skipped,
            time.time() - t0,
        )

        # --- Stitch ---
        t_stitch = time.time()
        ppm = float(np.median(ppm_samples)) if ppm_samples else 30.0
        self.logger.info("Using estimated PPM=%.2f from %d image(s)", ppm, len(ppm_samples))
        canvas, placed_indices, _ = stitch_geolocated_images(
            match_images, coordinates, ppm=ppm,
            preview_path=preview_path, progress_cb=progress_cb,
            render_images=render_images,
            gps_weight=eff_gps_weight,
        )
        elapsed_stitch = time.time() - t_stitch

        if canvas is None:
            raise RuntimeError("Stitcher returned no output")

        self.logger.info(
            "Stitched %d/%d images in %.1fs",
            len(placed_indices),
            len(match_images),
            elapsed_stitch,
        )

        # --- Save output ---
        _report("saving", None, None)
        date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        pictureset = re.sub(r"[^a-z0-9]+", "-", folder.name.lower()).strip("-")
        filename = f"{date_str}_{pictureset}_{self.test_type}.jpg"

        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = str(self.output_dir / filename)
        else:
            test_output_dir = Path(__file__).parent / "test_outputs"
            test_output_dir.mkdir(parents=True, exist_ok=True)
            out_path = str(test_output_dir / filename)

        cv2.imwrite(out_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.logger.info("Saved -> %s  (total %.1fs)", out_path, time.time() - t0)
        return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GPS + SIFT + Laplacian pyramid blending pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image_folder", help="Folder containing drone images")
    parser.add_argument(
        "--csv",
        default=None,
        help="Metadata CSV path (default: local-hawk-ai/mapping/generated_csv/<pictureset>_<hash>.csv; auto-extracted if absent)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory for the result JPEG (default: mapping/test_outputs)",
    )
    parser.add_argument(
        "--test-type",
        default="gps_sift",
        help="Label used in the output filename: YYYY-MM-DD_HH-MM-SS_<pictureset>_<test-type>.jpg",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--min-altitude",
        type=float,
        default=None,
        help="Reject images with Altitude below this threshold (meters). "
             "Useful for filtering out takeoff/landing/low-flight frames.",
    )
    parser.add_argument(
        "--min-altitude-ft",
        type=float,
        default=None,
        help="Same as --min-altitude but specified in feet. Overrides --min-altitude.",
    )
    parser.add_argument(
        "--hfov",
        type=float,
        default=None,
        help="Camera horizontal field of view in degrees (overrides CAMERA_HFOV_DEG env/default). "
             "Examples: 86 for HERO11 Linear 1x, 61 for Wide 2x, 46 for Linear 2x.",
    )
    parser.add_argument(
        "--gimbal",
        choices=("nadir", "fixed"),
        default=None,
        help="Gimbal compensation mode: 'nadir' (main aircraft nadir gimbal, default) or "
             "'fixed' (apply 3D pitch/roll from CSV Pitch/Roll columns for gimbal-less Matrice).",
    )
    parser.add_argument(
        "--attitude-damping",
        type=float,
        default=1.0,
        help="Pitch/roll damping factor in [0, 1] when --gimbal=fixed.",
    )
    parser.add_argument(
        "--gps-weight",
        type=float,
        default=None,
        help="Soft GPS anchor weight in global pose refinement (overrides STITCHER_GPS_WEIGHT; "
             "default 1.5 balances Here4 and Matrice; try 2.5-3.0 for ultra-straight RTK/Here4 runs).",
    )
    parser.add_argument(
        "--allow-missing-telemetry",
        dest="require_telemetry",
        action="store_false",
        help="Keep rows whose altitude or heading had to be defaulted to 0 "
             "(i.e. no XMP, EXIF, or sidecar JSON provided them). Default: drop them.",
    )
    parser.set_defaults(require_telemetry=True)
    args = parser.parse_args()

    setup_logging(args.verbose)

    min_altitude_m = args.min_altitude
    if args.min_altitude_ft is not None:
        min_altitude_m = args.min_altitude_ft * 0.3048

    pipeline = GpsSiftPipeline(
        output_dir=args.output,
        test_type=args.test_type,
        verbose=args.verbose,
        min_altitude=min_altitude_m,
        require_telemetry=args.require_telemetry,
        hfov_deg=args.hfov,
        gimbal_mode=args.gimbal,
        attitude_damping=args.attitude_damping,
        gps_weight=args.gps_weight,
    )
    out_path = pipeline.run(args.image_folder, args.csv)
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
