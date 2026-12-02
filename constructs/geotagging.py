"""Geotagging helpers for detection candidates.

Supports both:
- Nadir gimbal mode (default, ``GIMBAL_MODE=nadir``): ignores aircraft pitch/roll
  (for the gimbal-stabilized main aircraft).
- Fixed-mount 3D attitude mode (``GIMBAL_MODE=fixed``): applies aerospace NED
  Euler rotation ``R_z(yaw) @ R_y(pitch) @ R_x(roll)`` (for gimbal-less test
  drones such as the Matrice).

Horizontal FOV defaults to ``DEFAULT_HFOV_DEG`` (86 deg for GoPro HERO11 Linear
unzoomed) and can be overridden via ``CAMERA_HFOV_DEG`` / ``GEOTAG_HFOV_DEG`` or
an explicit ``hfov_deg`` argument.
"""
from __future__ import annotations

import base64
import math
import os
from io import BytesIO
from typing import Optional, Sequence, Tuple

from PIL import Image

from constructs.image_types import CandidateImage, GeoLocation

EARTH_R_M = 6371000.0
DEFAULT_HFOV_DEG = 86.0
DEFAULT_GIMBAL_MODE = "nadir"


def get_default_hfov_deg() -> float:
    """Resolve default horizontal FOV from env (CAMERA_HFOV_DEG / GEOTAG_HFOV_DEG)."""
    for env_key in ("CAMERA_HFOV_DEG", "GEOTAG_HFOV_DEG"):
        raw = os.environ.get(env_key)
        if raw:
            try:
                val = float(raw)
                if _valid_hfov(val):
                    return val
            except ValueError:
                pass
    return DEFAULT_HFOV_DEG


def get_default_gimbal_mode() -> str:
    """Resolve gimbal mode ('nadir' or 'fixed') from GIMBAL_MODE env var."""
    mode = os.environ.get("GIMBAL_MODE", DEFAULT_GIMBAL_MODE).strip().lower()
    return "fixed" if mode == "fixed" else "nadir"


def get_default_attitude_damping() -> float:
    """Optional pitch/roll damping factor in [0, 1] via GIMBAL_ATTITUDE_DAMPING."""
    raw = os.environ.get("GIMBAL_ATTITUDE_DAMPING")
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and 0.0 <= val <= 1.0:
                return val
        except ValueError:
            pass
    return 1.0


def bbox_center(bbox: Sequence[float]) -> Tuple[float, float]:
    """Floating-point center of an xyxy box."""
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def geotag_pixel(
    origin: GeoLocation,
    heading_deg: float,
    px: float,
    py: float,
    image_width: float,
    image_height: float,
    hfov_deg: Optional[float] = None,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    use_attitude: bool = False,
    attitude_damping: float = 1.0,
) -> GeoLocation:
    """Project a pixel to WGS-84 lat/lon under nadir or 3D fixed-mount model.

    Args:
        origin: Drone/aircraft GPS position with altitude (AGL)
        heading_deg: Aircraft heading in degrees clockwise from north
        px, py: Pixel coordinates to project
        image_width, image_height: Image dimensions in pixels
        hfov_deg: Horizontal field of view in degrees (defaults to env/86 deg)
        pitch_deg: Aircraft pitch in degrees (nose-up positive), used if use_attitude=True
        roll_deg: Aircraft roll in degrees (right-wing-down positive), used if use_attitude=True
        use_attitude: Apply 3D pitch/roll rotation (for gimbal-less platforms)
        attitude_damping: Scale factor on pitch/roll in [0, 1]

    Returns:
        GeoLocation with projected lat/lon
    """
    eff_hfov = get_default_hfov_deg() if hfov_deg is None else float(hfov_deg)
    hfov_rad = math.radians(eff_hfov)
    fx = (image_width / 2.0) / math.tan(hfov_rad / 2.0)

    # Camera ray in aircraft body NED frame (X=forward/nose, Y=right/starboard, Z=down):
    # top of image (py < H/2) points toward aircraft nose (+X), right (px > W/2) -> +Y.
    x_body = (image_height / 2.0 - py) / fx
    y_body = (px - image_width / 2.0) / fx
    z_body = 1.0

    if use_attitude:
        damp = max(0.0, min(1.0, float(attitude_damping)))
        r = math.radians(damp * float(roll_deg))
        p = math.radians(damp * float(pitch_deg))
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        # Apply R_x(roll) then R_y(pitch)
        x1 = x_body
        y1 = cr * y_body - sr * z_body
        z1 = sr * y_body + cr * z_body
        x2 = cp * x1 + sp * z1
        y2 = y1
        z2 = -sp * x1 + cp * z1
    else:
        x2, y2, z2 = x_body, y_body, z_body

    if z2 <= 1e-3:
        raise ValueError("Projected camera ray points at or above the horizon")

    # Rotate by heading (yaw) from body frame to Earth NED frame
    yaw_rad = math.radians(heading_deg)
    cos_yaw, sin_yaw = math.cos(yaw_rad), math.sin(yaw_rad)
    north_dir = cos_yaw * x2 - sin_yaw * y2
    east_dir = sin_yaw * x2 + cos_yaw * y2

    scale = float(origin.alt) / z2
    north_m = north_dir * scale
    east_m = east_dir * scale

    distance = math.sqrt(east_m * east_m + north_m * north_m)
    bearing = math.atan2(east_m, north_m)
    lat, lon = _inverse_haversine(
        math.radians(origin.lat),
        math.radians(origin.lon),
        distance,
        bearing,
    )
    return GeoLocation(lat=lat, lon=lon)


def geotag_candidate(
    candidate: CandidateImage,
    hfov_deg: Optional[float] = None,
    use_attitude: Optional[bool] = None,
    attitude_damping: Optional[float] = None,
) -> Optional[GeoLocation]:
    """Geotag a candidate from source metadata and bbox center, or None.

    Args:
        candidate: CandidateImage with source.meta containing GPS and heading
        hfov_deg: Horizontal field of view in degrees (None -> env/default)
        use_attitude: True to apply pitch/roll compensation, False for nadir
            (None -> GIMBAL_MODE env var, default 'nadir')
        attitude_damping: Pitch/roll scale factor in [0, 1] (None -> env/1.0)

    Returns:
        GeoLocation with projected ground coordinates, or None if data is invalid
    """
    source = getattr(candidate, "source", None)
    meta = getattr(source, "meta", None) if source is not None else None
    location = getattr(meta, "location", None) if meta is not None else None
    if source is None or meta is None or location is None:
        return None

    eff_hfov = get_default_hfov_deg() if hfov_deg is None else float(hfov_deg)
    eff_use_att = (get_default_gimbal_mode() == "fixed") if use_attitude is None else bool(use_attitude)
    eff_damp = get_default_attitude_damping() if attitude_damping is None else float(attitude_damping)

    heading = getattr(meta, "heading", 0.0)
    pitch = getattr(meta, "gimbal_pitch", 0.0) or 0.0
    roll = getattr(meta, "gimbal_roll", 0.0) or 0.0
    if not _all_finite(
        location.lat,
        location.lon,
        location.alt,
        heading,
        eff_hfov,
        pitch,
        roll,
        eff_damp,
    ):
        return None
    if location.alt <= 0.0:
        return None
    if not _valid_hfov(eff_hfov):
        return None

    bbox = getattr(candidate, "bbox", None)
    if not _valid_bbox(bbox):
        return None
    cx, cy = bbox_center(bbox)
    if not _all_finite(cx, cy):
        return None

    size = _image_size_from_b64(getattr(source, "base64_image", None))
    if size is None:
        return None
    image_width, image_height = size

    try:
        result = geotag_pixel(
            location,
            heading_deg=float(heading),
            px=cx,
            py=cy,
            image_width=float(image_width),
            image_height=float(image_height),
            hfov_deg=eff_hfov,
            pitch_deg=float(pitch),
            roll_deg=float(roll),
            use_attitude=eff_use_att,
            attitude_damping=eff_damp,
        )
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None

    if not _all_finite(result.lat, result.lon):
        return None
    return result


def _inverse_haversine(
    lat_rad: float,
    lon_rad: float,
    dist_m: float,
    bearing_rad: float,
) -> Tuple[float, float]:
    """Compute new lat/lon given origin, distance, and bearing using spherical Earth."""
    radius = EARTH_R_M
    new_lat = math.asin(
        math.sin(lat_rad) * math.cos(dist_m / radius)
        + math.cos(lat_rad) * math.sin(dist_m / radius) * math.cos(bearing_rad)
    )
    new_lon = lon_rad + math.atan2(
        math.sin(bearing_rad) * math.sin(dist_m / radius) * math.cos(lat_rad),
        math.cos(dist_m / radius) - math.sin(lat_rad) * math.sin(new_lat),
    )
    return math.degrees(new_lat), math.degrees(new_lon)


def _all_finite(*values: object) -> bool:
    for value in values:
        try:
            if not math.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _valid_hfov(hfov_deg: float) -> bool:
    try:
        hfov = float(hfov_deg)
    except (TypeError, ValueError):
        return False
    return math.isfinite(hfov) and 0.0 < hfov < 180.0


def _valid_bbox(bbox: object) -> bool:
    if not isinstance(bbox, Sequence) or isinstance(bbox, (str, bytes)):
        return False
    if len(bbox) != 4:
        return False
    return _all_finite(*bbox)


def _image_size_from_b64(b64_image: object) -> Optional[Tuple[int, int]]:
    """Extract image dimensions from base64-encoded image data."""
    if not isinstance(b64_image, (str, bytes)) or not b64_image:
        return None
    # Strip data URL prefix if present
    if isinstance(b64_image, str) and "," in b64_image:
        b64_image = b64_image.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64_image, validate=False)
    except (TypeError, ValueError):
        return None
    if not raw:
        return None
    try:
        with Image.open(BytesIO(raw)) as img:
            width, height = img.size
    except Exception:
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height
