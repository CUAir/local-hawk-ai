import cv2
import numpy as np
import gc
import math
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor


def _init_opencv_threads() -> int:
    env_threads = os.environ.get("STITCHER_CV_THREADS") or os.environ.get("OPENCV_NUM_THREADS")
    if env_threads:
        try:
            n = max(1, int(env_threads))
            cv2.setNumThreads(n)
            return n
        except ValueError:
            pass
    if sys.platform == "darwin":
        cv2.setNumThreads(1)
        return 1
    n = max(1, min(4, os.cpu_count() or 4))
    cv2.setNumThreads(n)
    return n


_init_opencv_threads()
cv2.ocl.setUseOpenCL(False)

MAX_CANVAS_DIM = 10000
NEIGHBOR_RADIUS_M = 150.0
MAX_ANCHORS = 8
MAX_LINKS_PER_IMAGE = 4   # Keep up to 4 valid anchors per image for loop closure
EARLY_EXIT_INLIERS = 200  # Stop checking more anchors once MAX_LINKS_PER_IMAGE strong links are found
RATIO_TEST = 0.75         # Lowe's recommended threshold; tighter reduces false matches in repetitive terrain
RANSAC_REPROJ = 6.0
SIFT_FEATURES = 3000
SIFT_CONTRAST = 0.005
CLAHE_CLIP = 2.0
CLAHE_TILE = 8
AKAZE_THRESH = 0.005
AKAZE_RATIO_TEST = 0.90
GPS_DIR_COS_MIN = 0.35    # Require SIFT-predicted direction within ~70 deg of GPS direction
GPS_MAG_MIN = 0.1
GPS_MAG_MAX = 2.5         # Reject if SIFT says image is >2.5x farther than GPS suggests
GPS_MIN_DIST_M = 2.0
GPS_ABS_MAX_M = 22.0              # GPS absolute position tolerance; beyond this, try to GPS-correct rather than reject
GPS_ABS_CORRECT_MIN_INLIERS = 30  # If inliers >= this and GPS abs fails, shift chain to GPS position instead of rejecting
MIN_PLACEMENT_INLIERS = 25        # Minimum RANSAC inliers for passes 2+ (lenient for harder datasets)
MIN_PLACEMENT_INLIERS_PASS1 = 50  # Stricter floor for pass 1 (sparse anchor graph = higher bad-seed risk)
LOOP_CLOSURE_MIN_INLIERS = 60     # Minimum RANSAC inliers for cross-leg loop-closure links
LOOP_CLOSURE_MAX_NEIGHBORS = 3    # Max unlinked spatial neighbors checked per image
GPS_REFINE_WEIGHT = float(os.environ.get("STITCHER_GPS_WEIGHT", "1.5"))  # Soft GPS anchor weight in global solve
ROT_PRIOR_WEIGHT_FRAC = 0.25      # Initial pass unit-scale / north-up prior weight fraction of image size
SCALE_LOCK_WEIGHT_FRAC = 1.2      # Pass-2 gentle scale-consistency prior keeping each image's solved rotation

PREVIEW_EVERY = 25
REFINE_MAX_ITERS = 40
REFINE_STEP = 0.3         # Larger step works now that initial poses are similarity transforms
REFINE_EARLY_STOP = 1e-5
LAPLACIAN_LEVELS = 6
BLEND_MEM_BUDGET = 2.0 * 1024 ** 3   # 2 GB cap for float32 Laplacian accumulator
NUM_WORKERS = max(1, int(os.environ.get("STITCHER_WORKERS", str(min(8, os.cpu_count() or 4)))))  # Parallel workers
GAIN_COMPENSATION = True  # Normalize per-channel RGB brightness across overlaps before blending
GAIN_CLIP = (0.72, 1.38)  # Clamp per-channel gain to avoid over-correction on outlier exposures
GAIN_SCALE = 0.25         # Downsample factor for fallback gain compensator feed
SEAM_SCALE = 0.30         # Max downsample factor for gain compensation + DP optimal seam finding
SEAM_MAX_DIM = 1500       # Cap seam-finder canvas dimension for fast, crisp DP seams
SEAM_FEATHER_SIGMA = 8.0  # Gaussian feather radius (output px) around optimal seams
VORONOI_FEATHER_SIGMA = 5  # Legacy Voronoi fallback feather radius in output pixels
ENABLE_BRIDGE_MATCHING = True
HARSH_BREAK_MAX_PASSES = 5
HARSH_BREAK_MIN_BOUNDARY_PX = 50
HARSH_BREAK_SSIM_THRESH = 0.25
HARSH_BREAK_DIFF_THRESH = 50.0
HARSH_BREAK_MIN_OVERLAP_FRAC = 0.10


def _map_radians(deg):
    return deg * np.pi / 180.0


def _get_gps_pixel_delta(coord1, coord2, ref_lat, PPM):
    """Returns (dx, dy) in pixels from coord1 to coord2."""
    R = 6378137.0
    lat1, lon1 = _map_radians(coord1[0]), _map_radians(coord1[1])
    lat2, lon2 = _map_radians(coord2[0]), _map_radians(coord2[1])
    dy_m = (lat2 - lat1) * R
    dx_m = (lon2 - lon1) * R * np.cos(_map_radians(ref_lat))
    return dx_m * PPM, -dy_m * PPM


def _homography_area_ratio(H, w, h):
    """Estimate area scale change by projecting image corners through H."""
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(corners, H)
    return abs(cv2.contourArea(dst)) / (w * h + 1e-6)


def _nearest_placed(i, placed_indices, positions):
    best_d, nearest = np.inf, None
    for j in placed_indices:
        d = np.hypot(positions[i][0] - positions[j][0], positions[i][1] - positions[j][1])
        if d < best_d:
            best_d, nearest = d, j
    return nearest, best_d


def _valid_H(H):
    """Return True if H is finite and non-degenerate."""
    return (np.all(np.isfinite(H)) and
            abs(np.linalg.det(H[:2, :2])) > 1e-5)


def _cell_key(xy, cell_size):
    return (int(np.floor(xy[0] / cell_size)), int(np.floor(xy[1] / cell_size)))


def _grid_add(grid, idx, pos, cell_size):
    grid.setdefault(_cell_key(pos, cell_size), []).append(idx)


def _grid_candidates(grid, pos, cell_size):
    cx, cy = _cell_key(pos, cell_size)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            yield from grid.get((cx + dx, cy + dy), [])


def _connected_components(nodes, adj):
    """Return connected components, largest first; prefer component containing 0 on ties."""
    remaining = set(nodes)
    components = []
    while remaining:
        start = next(iter(remaining))
        comp = []
        stack = [start]
        remaining.remove(start)
        while stack:
            node = stack.pop()
            comp.append(node)
            for nb in adj.get(node, set()):
                if nb in remaining:
                    remaining.remove(nb)
                    stack.append(nb)
        components.append(sorted(comp))
    components.sort(key=lambda comp: (len(comp), 0 in comp), reverse=True)
    return components


def _remove_indices(placed_indices, placed_info, indices, reason):
    """Remove indices from final assembly bookkeeping."""
    to_remove = [idx for idx in indices if idx in placed_info]
    if not to_remove:
        return
    print(f"  Removing {len(to_remove)} image(s) ({reason}): {sorted(to_remove)}")
    remove_set = set(to_remove)
    placed_indices[:] = [idx for idx in placed_indices if idx not in remove_set]
    for idx in remove_set:
        placed_info.pop(idx, None)


# opencv-python 5.x dropped AKAZE from the base wheel (it lives in
# opencv-contrib-python). AKAZE is only ever a conditional fallback here - see
# `akaze_poor` and the `des_a_new is not None` guards below, which already treat
# absent AKAZE descriptors as a normal state - so a missing detector degrades
# the stitch to SIFT-only rather than killing the whole run with an
# AttributeError before the first image is placed. Warned once, not per image.
_AKAZE_WARNED = False


def _make_akaze():
    global _AKAZE_WARNED
    factory = getattr(cv2, "AKAZE_create", None)
    if factory is None:
        if not _AKAZE_WARNED:
            _AKAZE_WARNED = True
            print("  [features] cv2.AKAZE_create unavailable "
                  f"(opencv {cv2.__version__}); running SIFT-only. Install "
                  "opencv-contrib-python, or pin opencv-python<5, to restore "
                  "the AKAZE fallback and its stitch quality.")
        return None
    try:
        return factory(threshold=AKAZE_THRESH)
    except Exception as e:
        if not _AKAZE_WARNED:
            _AKAZE_WARNED = True
            print(f"  [features] AKAZE unavailable ({e}); running SIFT-only.")
        return None


def _make_sift_matcher():
    """Fast FLANN KD-Tree matcher for float32 SIFT descriptors (falls back to BF)."""
    try:
        return cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
    except Exception:
        return cv2.BFMatcher(cv2.NORM_L2)


def _knn_good_matches(matcher, des_new, des_ref, ratio_test: float, is_float: bool = True):
    """Run k=2 KNN matching + Lowe ratio test with safe dtype/size guards."""
    if des_new is None or des_ref is None or len(des_new) < 2 or len(des_ref) < 2:
        return []
    if is_float:
        d1 = np.ascontiguousarray(des_new, dtype=np.float32)
        d2 = np.ascontiguousarray(des_ref, dtype=np.float32)
    else:
        d1, d2 = des_new, des_ref
    try:
        matches = matcher.knnMatch(d1, d2, k=2)
    except cv2.error:
        return []
    return [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < ratio_test * pair[1].distance]


def _refine_poses_global(
    images: List[np.ndarray],
    placed_indices: List[int],
    placed_info: Dict,
    placement_links: List[Tuple[int, int, np.ndarray, int]],
    coordinates: List[Tuple[float, float]],
    ref_lat: float,
    PPM: float,
    gps_weight: Optional[float] = None,
) -> float:
    """
    Two-pass global 4-DOF similarity pose-graph solver:
      H_k = [[a_k, -b_k, tx_k], [b_k, a_k, ty_k], [0, 0, 1]]

    Pass 1: Solve jointly over all pairwise SIFT/AKAZE links, soft GPS center
            anchors, and a weak unit-scale/north-up prior.
    Pass 2: Keep each frame's SIFT-solved rotation theta_k while gently pulling
            scales toward the global median scale s_med (prevents rectangular
            fields from pinching in the center or flaring at the ends without
            fighting local SIFT seam alignment).

    Returns mean absolute change across updated H matrices.
    """
    active = [idx for idx in placed_indices if idx in placed_info and not placed_info[idx].get("gps_fallback", False)]
    if len(active) < 2 or not placement_links:
        return 0.0

    idx_to_k = {idx: k for k, idx in enumerate(active)}
    valid_links = [
        (i, j, H_ij, inl)
        for (i, j, H_ij, inl) in placement_links
        if i in idx_to_k and j in idx_to_k
    ]
    if not valid_links:
        return 0.0

    eff_gps_weight = float(gps_weight) if (gps_weight is not None and np.isfinite(gps_weight) and gps_weight >= 0.0) else float(GPS_REFINE_WEIGHT)
    n = len(active)
    n_vars = 4 * n  # per image: [a_k, b_k, tx_k, ty_k]
    h0, w0 = images[0].shape[:2]

    def _solve_once(targets_ab=None, w_ab_frac: float = ROT_PRIOR_WEIGHT_FRAC):
        n_rows = len(valid_links) * 8 + n * 4
        A = np.zeros((n_rows, n_vars), dtype=np.float64)
        rhs = np.zeros(n_rows, dtype=np.float64)
        row = 0

        # 1. Pairwise SIFT similarity constraints: H_i @ p == H_j @ (H_ij @ p)
        for i, j, H_ij, inliers in valid_links:
            ki, kj = idx_to_k[i], idx_to_k[j]
            h_i, w_i = images[i].shape[:2]
            pts = np.float32([
                [0.25 * w_i, 0.25 * h_i],
                [0.75 * w_i, 0.25 * h_i],
                [0.75 * w_i, 0.75 * h_i],
                [0.25 * w_i, 0.75 * h_i],
            ]).reshape(-1, 1, 2)
            qts = cv2.perspectiveTransform(pts, H_ij).reshape(-1, 2)
            pts2 = pts.reshape(-1, 2)
            w_sift = math.sqrt(max(float(inliers), 10.0)) * 0.5

            for (x, y), (u, v) in zip(pts2, qts):
                # X equation: a_i*x - b_i*y + tx_i - a_j*u + b_j*v - tx_j = 0
                A[row, 4 * ki + 0] = w_sift * x
                A[row, 4 * ki + 1] = -w_sift * y
                A[row, 4 * ki + 2] = w_sift
                A[row, 4 * kj + 0] = -w_sift * u
                A[row, 4 * kj + 1] = w_sift * v
                A[row, 4 * kj + 2] = -w_sift
                row += 1
                # Y equation: b_i*x + a_i*y + ty_i - b_j*u - a_j*v - ty_j = 0
                A[row, 4 * ki + 0] = w_sift * y
                A[row, 4 * ki + 1] = w_sift * x
                A[row, 4 * ki + 3] = w_sift
                A[row, 4 * kj + 0] = -w_sift * v
                A[row, 4 * kj + 1] = -w_sift * u
                A[row, 4 * kj + 3] = -w_sift
                row += 1

        # 2. Soft GPS center anchors + rotation-preserving scale prior
        for idx in active:
            k = idx_to_k[idx]
            h_i, w_i = images[idx].shape[:2]
            cx, cy = w_i * 0.5, h_i * 0.5
            dx_gps, dy_gps = _get_gps_pixel_delta(coordinates[0], coordinates[idx], ref_lat, PPM)
            gps_x = w0 * 0.5 + dx_gps
            gps_y = h0 * 0.5 + dy_gps

            # Anchor image 0 slightly tighter so canvas origin stays near (0, 0)
            w_gps = eff_gps_weight * (2.0 if idx == 0 else 1.0)
            A[row, 4 * k + 0] = w_gps * cx
            A[row, 4 * k + 1] = -w_gps * cy
            A[row, 4 * k + 2] = w_gps
            rhs[row] = w_gps * gps_x
            row += 1

            A[row, 4 * k + 0] = w_gps * cy
            A[row, 4 * k + 1] = w_gps * cx
            A[row, 4 * k + 3] = w_gps
            rhs[row] = w_gps * gps_y
            row += 1

            w_ab = w_ab_frac * max(w_i, h_i)
            ta, tb = (1.0, 0.0) if targets_ab is None else targets_ab[k]
            A[row, 4 * k + 0] = w_ab
            rhs[row] = w_ab * ta
            row += 1

            A[row, 4 * k + 1] = w_ab
            rhs[row] = w_ab * tb
            row += 1

        sol, _, _, _ = np.linalg.lstsq(A[:row], rhs[:row], rcond=None)
        return sol

    try:
        # Pass 1: initial free-scale solve
        sol = _solve_once(targets_ab=None, w_ab_frac=ROT_PRIOR_WEIGHT_FRAC)
        # Pass 2 (2 iterations): keep each image's solved rotation theta_k,
        # gently pull scale toward global median scale s_med.
        if SCALE_LOCK_WEIGHT_FRAC > ROT_PRIOR_WEIGHT_FRAC:
            for _ in range(2):
                scales = [math.hypot(sol[4 * k], sol[4 * k + 1]) for k in range(n)]
                s_med = float(np.median(scales))
                if not (np.isfinite(s_med) and 0.35 <= s_med <= 2.8):
                    break
                targets_ab = []
                for k in range(n):
                    theta = math.atan2(sol[4 * k + 1], sol[4 * k])
                    targets_ab.append((s_med * math.cos(theta), s_med * math.sin(theta)))
                sol = _solve_once(targets_ab=targets_ab, w_ab_frac=SCALE_LOCK_WEIGHT_FRAC)
    except np.linalg.LinAlgError:
        return 0.0

    # Validate all solved transforms before committing
    candidate_Hs = {}
    for idx in active:
        k = idx_to_k[idx]
        a, b, tx, ty = sol[4 * k : 4 * k + 4]
        scale = math.hypot(a, b)
        if not (np.isfinite(scale) and 0.35 <= scale <= 2.8 and np.isfinite(tx) and np.isfinite(ty)):
            print(f"  [refine] skipped global update (img {idx} out-of-range scale={scale:.3f})")
            return 0.0
        H_new = np.array([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        if not _valid_H(H_new):
            print(f"  [refine] skipped global update (img {idx} degenerate H)")
            return 0.0
        candidate_Hs[idx] = H_new

    deltas = []
    for idx, H_new in candidate_Hs.items():
        deltas.append(float(np.mean(np.abs(H_new - placed_info[idx]["H"]))))
        placed_info[idx]["H"] = H_new
    return float(np.mean(deltas)) if deltas else 0.0


def _extract_sift_one(args):
    """Extract SIFT features (plus cached enhanced grayscale) for one image.
    AKAZE is computed lazily only if SIFT fails to link an image."""
    i, img = args
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    enhanced = clahe.apply(gray)
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES, contrastThreshold=SIFT_CONTRAST)
    kp_s, des_s = sift.detectAndCompute(enhanced, None)
    if des_s is not None:
        des_s = np.ascontiguousarray(des_s, dtype=np.float32)
    return i, [kp_s, des_s, None, None, False, enhanced]


def _ensure_akaze(feat_entry):
    """Lazily compute AKAZE features for an image only when SIFT fallback is needed."""
    if feat_entry[4]:
        return feat_entry[2], feat_entry[3]
    akaze = _make_akaze()
    if akaze is None:
        feat_entry[4] = True
        return None, None
    kp_a, des_a = akaze.detectAndCompute(feat_entry[5], None)
    feat_entry[2] = kp_a
    feat_entry[3] = des_a
    feat_entry[4] = True
    return kp_a, des_a


def _extract_one(args):
    """Backward-compatible wrapper returning (i, (kp_s, des_s, kp_a, des_a))."""
    i, entry = _extract_sift_one(args)
    kp_a, des_a = _ensure_akaze(entry)
    return i, (entry[0], entry[1], kp_a, des_a)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def stitch_geolocated_images(images: List[np.ndarray],
                              coordinates: List[Tuple[float, float]],
                              match_threshold: int = 10,
                              skip_assembly: bool = False,
                              ppm: float = 30.0,
                              preview_path=None,
                              progress_cb=None,
                              render_images: Optional[List[np.ndarray]] = None,
                              gps_weight: Optional[float] = None):
    """
    GPS-guided SIFT stitcher using two-pass 4-DOF global pose-graph refinement,
    per-channel RGB exposure compensation, content-aware DP optimal seams, and
    6-level tile-cropped Laplacian pyramid blending.

    images: Preprocessed images used for SIFT/AKAZE matching (typically CLAHE-enhanced
        for high recall on smooth fields).
    render_images: Optional natural-RGB images aligned 1:1 with `images` to use for
        final blending and previews (two-stream pipeline: avoids CLAHE artifacts in
        the rendered orthomosaic). Defaults to `images` when omitted.
    gps_weight: Optional override for GPS_REFINE_WEIGHT in global pose refinement.
    preview_path: where to write the running unblended composite of everything
        placed so far. None disables previews entirely.
    progress_cb: called as progress_cb(phase, done, total) at phase boundaries
        and as countable work advances. done/total are None for phases with no
        per-unit measure. Never allowed to break the run - see _report.

    Returns (canvas, placed_indices, placed_info).
    """
    if not images:
        return None, [], {}

    num_images = len(images)
    blend_images = (
        render_images
        if (render_images is not None and len(render_images) == num_images)
        else images
    )

    def _report(phase, done=None, total=None):
        """Progress reporting is diagnostic, so a broken callback must never
        take the stitch down with it."""
        if progress_cb is None:
            return
        try:
            progress_cb(phase, done, total)
        except Exception:
            pass

    # Preview cadence scales with the run: every placement on a short flight
    # (where the fixed PREVIEW_EVERY=25 meant a 30-image run got one preview
    # after the first ten), thinning out on a long one so writing the preview
    # never starts costing more than placing the images.
    preview_every = max(1, min(PREVIEW_EVERY, num_images // 20))
    PPM = float(ppm) if np.isfinite(ppm) and ppm > 0 else 30.0
    print(f"Using PPM={PPM:.2f} for GPS constraints")
    ref_lat = coordinates[0][0]

    # Convert GPS coords to metric offsets from first image
    R = 6378137.0
    lat0, lon0 = _map_radians(coordinates[0][0]), _map_radians(coordinates[0][1])
    positions = []
    for lat, lon in coordinates:
        lr, lor = _map_radians(lat), _map_radians(lon)
        positions.append(((lor - lon0) * R * np.cos(lat0), (lr - lat0) * R))

    # Dynamic neighbor search radius: ~2.2x typical image ground width, bounded in [60m, NEIGHBOR_RADIUS_M]
    median_max_dim = float(np.median([max(im.shape[:2]) for im in images]))
    footprint_m = median_max_dim / max(PPM, 1e-3)
    neighbor_radius_m = min(NEIGHBOR_RADIUS_M, max(60.0, 2.2 * footprint_m))

    placed_info: Dict = {0: {"H": np.eye(3, dtype=np.float64), "pos": positions[0]}}
    placed_indices = [0]
    cell_size = neighbor_radius_m
    placed_grid: Dict[Tuple[int, int], List[int]] = {}
    _grid_add(placed_grid, 0, positions[0], cell_size)

    # --- PARALLEL feature extraction (SIFT only; AKAZE computed lazily on demand) ---
    print(f"Pre-computing SIFT features ({NUM_WORKERS} workers, nfeatures={SIFT_FEATURES}, lazy AKAZE, radius={neighbor_radius_m:.0f}m)...")
    _report("features", 0, num_images)
    img_features = [None] * num_images
    extracted = 0
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for i, feat in executor.map(_extract_sift_one, enumerate(images)):
            img_features[i] = feat
            extracted += 1
            _report("features", extracted, num_images)
            if (i + 1) % 50 == 0:
                print(f"  Extracted {i+1}/{num_images}")
    _report("placing", len(placed_indices), num_images)

    import threading as _threading
    _tls = _threading.local()

    def _thread_sift_matcher():
        m = getattr(_tls, "sift_matcher", None)
        if m is None:
            m = _make_sift_matcher()
            _tls.sift_matcher = m
        return m

    def _thread_ham_matcher():
        m = getattr(_tls, "ham_matcher", None)
        if m is None:
            m = cv2.BFMatcher(cv2.NORM_HAMMING)
            _tls.ham_matcher = m
        return m

    unplaced = set(range(1, num_images))
    pass_num = 1
    # Collect (i, anchor, H_i_to_anchor, inliers) from successful placements & loop closures
    placement_links: List[Tuple[int, int, np.ndarray, int]] = []

    def _try_link_candidate(
        i: int,
        idx: int,
        h_n: int,
        w_n: int,
        kp_new,
        des_new,
        kp_ref,
        des_ref,
        matcher,
        ratio_test: float,
        pass_min: int,
        is_float: bool = True,
    ):
        if des_new is None or des_ref is None:
            return None
        if len(kp_new) < max(pass_min, match_threshold // 2):
            return None
        if len(kp_ref) < max(pass_min, match_threshold // 2):
            return None

        good = _knn_good_matches(matcher, des_new, des_ref, ratio_test, is_float=is_float)
        if len(good) < max(pass_min, match_threshold // 2):
            return None

        src_pts = np.float32([kp_new[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # Similarity transform is still the primary model.
        M_sim, mask = cv2.estimateAffinePartial2D(
            src_pts, dst_pts, method=cv2.RANSAC,
            ransacReprojThreshold=RANSAC_REPROJ)
        if M_sim is None or mask is None:
            return None
        inliers = int(mask.sum())
        if inliers < max(pass_min, match_threshold // 2):
            return None
        H_rel = np.vstack([M_sim, [0, 0, 1]])  # 2x3 -> 3x3, no projective row

        area_ratio = _homography_area_ratio(H_rel, w_n, h_n)
        if area_ratio < 0.3 or area_ratio > 3.0:
            return None

        try:
            rot_deg = abs(np.degrees(np.arctan2(H_rel[1, 0], H_rel[0, 0])))
        except Exception:
            rot_deg = 0.0
        if rot_deg > 20.0:
            return None

        center_new = np.float32([[[w_n / 2, h_n / 2]]])
        proj_center = cv2.perspectiveTransform(center_new, H_rel)[0][0]
        h_ref, w_ref = images[idx].shape[:2]
        vec_sift = np.array([proj_center[0] - w_ref / 2,
                             proj_center[1] - h_ref / 2])
        exp_dx, exp_dy = _get_gps_pixel_delta(coordinates[idx], coordinates[i],
                                              ref_lat, PPM)
        vec_gps = np.array([exp_dx, exp_dy])
        mag_sift = np.linalg.norm(vec_sift)
        mag_gps = np.linalg.norm(vec_gps)
        if mag_gps > GPS_MIN_DIST_M * PPM:
            cos_sim = np.dot(vec_sift, vec_gps) / (mag_sift * mag_gps + 1e-10)
            if cos_sim < GPS_DIR_COS_MIN:
                return None
            if mag_sift < GPS_MAG_MIN * mag_gps or mag_sift > GPS_MAG_MAX * mag_gps:
                return None

        H_cand = placed_info[idx]["H"].dot(H_rel)
        H_cand_norm = H_cand.copy()
        H_cand_norm[2, 0] = 0.0
        H_cand_norm[2, 1] = 0.0
        if abs(H_cand_norm[2, 2]) > 1e-10:
            H_cand_norm /= H_cand_norm[2, 2]
        actual_c = cv2.perspectiveTransform(
            np.float32([[[w_n / 2, h_n / 2]]]), H_cand_norm)[0][0]
        h0, w0 = images[0].shape[:2]
        abs_dx, abs_dy = _get_gps_pixel_delta(
            coordinates[0], coordinates[i], ref_lat, PPM)
        gps_c = np.array([w0 / 2 + abs_dx, h0 / 2 + abs_dy])
        gps_abs_dev_m = np.linalg.norm(actual_c - gps_c) / PPM
        if gps_abs_dev_m > GPS_ABS_MAX_M:
            if inliers < GPS_ABS_CORRECT_MIN_INLIERS:
                return None  # Too few inliers to trust rotation/scale -- reject
            corr = gps_c - actual_c
            T_corr = np.eye(3, dtype=np.float64)
            T_corr[0, 2] = corr[0]
            T_corr[1, 2] = corr[1]
            H_cand_norm = T_corr.dot(H_cand_norm)

        return H_cand_norm, H_rel, inliers

    match_pool = ThreadPoolExecutor(max_workers=NUM_WORKERS)
    try:
        while unplaced:
            print(f"--- Pass {pass_num} (unplaced: {len(unplaced)}) ---")
            placed_in_pass = 0

            for i in sorted(unplaced):
                img_to_add = images[i]
                feat_i = img_features[i]
                kp_s_new, des_s_new = feat_i[0], feat_i[1]
                h_n, w_n = img_to_add.shape[:2]

                # Only check AKAZE upfront if SIFT itself is feature-poor
                sift_poor = (des_s_new is None or len(kp_s_new) < max(4, match_threshold // 2))
                if sift_poor:
                    kp_a_new, des_a_new = _ensure_akaze(feat_i)
                    akaze_poor = (des_a_new is None or len(kp_a_new) < max(4, match_threshold // 2))
                    if akaze_poor:
                        print(f"  Image {i}: poor features, GPS fallback.")
                        nearest, _ = _nearest_placed(i, placed_indices, positions)
                        if nearest is not None:
                            exp_dx, exp_dy = _get_gps_pixel_delta(coordinates[nearest], coordinates[i], ref_lat, PPM)
                            T = np.array([[1, 0, exp_dx], [0, 1, exp_dy], [0, 0, 1]], dtype=np.float64)
                            placed_H = placed_info[nearest]["H"].dot(T)
                        else:
                            placed_H = np.eye(3, dtype=np.float64)
                        placed_indices.append(i)
                        placed_info[i] = {"H": placed_H, "pos": positions[i], "gps_fallback": True}
                        unplaced.remove(i)
                        placed_in_pass += 1
                        _grid_add(placed_grid, i, positions[i], cell_size)
                        _report("placing", len(placed_indices), num_images)
                        continue

                # Find GPS-close placed images as anchor candidates
                potential_anchors = []
                for idx in _grid_candidates(placed_grid, positions[i], cell_size):
                    dist_m = np.hypot(positions[i][0] - positions[idx][0],
                                      positions[i][1] - positions[idx][1])
                    if dist_m < neighbor_radius_m:
                        potential_anchors.append((idx, dist_m))
                if not potential_anchors:
                    for adj in (i - 1, i + 1):
                        if adj in placed_info:
                            dist_m = np.hypot(positions[i][0] - positions[adj][0],
                                              positions[i][1] - positions[adj][1])
                            if dist_m < NEIGHBOR_RADIUS_M * 1.5:
                                potential_anchors.append((adj, dist_m))
                potential_anchors.sort(key=lambda x: x[1])
                top_anchors = [idx for idx, _ in potential_anchors[:MAX_ANCHORS]]

                best_H_to_map = None
                best_anchor = None
                max_inliers = -1
                valid_anchor_links: List[Tuple[int, np.ndarray, int]] = []

                pass_min = MIN_PLACEMENT_INLIERS_PASS1 if pass_num == 1 else MIN_PLACEMENT_INLIERS

                # Parallel SIFT matching across top anchors (chunked so we can early-exit when strong links are found)
                def _match_sift_anchor(idx):
                    kp_s_ref, des_s_ref = img_features[idx][0], img_features[idx][1]
                    res = _try_link_candidate(
                        i, idx, h_n, w_n,
                        kp_s_new, des_s_new, kp_s_ref, des_s_ref,
                        _thread_sift_matcher(), RATIO_TEST, pass_min, is_float=True,
                    )
                    return idx, res

                if not sift_poor and top_anchors:
                    # First batch: closest MAX_LINKS_PER_IMAGE anchors in parallel
                    first_batch = top_anchors[:MAX_LINKS_PER_IMAGE]
                    rest_batch = top_anchors[MAX_LINKS_PER_IMAGE:]
                    for idx, cand in match_pool.map(_match_sift_anchor, first_batch):
                        if cand is not None:
                            H_cand_norm, H_rel, inliers = cand
                            valid_anchor_links.append((idx, H_rel, inliers))
                            if inliers > max_inliers:
                                max_inliers = inliers
                                best_H_to_map = H_cand_norm
                                best_anchor = idx
                    # Only check remaining anchors if we don't already have enough strong links
                    strong_cnt = sum(1 for _, _, inl in valid_anchor_links if inl >= EARLY_EXIT_INLIERS)
                    if rest_batch and strong_cnt < MAX_LINKS_PER_IMAGE:
                        for idx, cand in match_pool.map(_match_sift_anchor, rest_batch):
                            if cand is not None:
                                H_cand_norm, H_rel, inliers = cand
                                valid_anchor_links.append((idx, H_rel, inliers))
                                if inliers > max_inliers:
                                    max_inliers = inliers
                                    best_H_to_map = H_cand_norm
                                    best_anchor = idx

                # Lazy AKAZE fallback: ONLY run if SIFT failed to place this image
                if best_H_to_map is None and top_anchors:
                    kp_a_new, des_a_new = _ensure_akaze(feat_i)
                    if des_a_new is not None:
                        for idx in top_anchors[:4]:
                            kp_a_ref, des_a_ref = _ensure_akaze(img_features[idx])
                            cand = _try_link_candidate(
                                i, idx, h_n, w_n,
                                kp_a_new, des_a_new, kp_a_ref, des_a_ref,
                                _thread_ham_matcher(), AKAZE_RATIO_TEST, pass_min, is_float=False,
                            )
                            if cand is not None:
                                H_cand_norm, H_rel, inliers = cand
                                valid_anchor_links.append((idx, H_rel, inliers))
                                if inliers > max_inliers:
                                    max_inliers = inliers
                                    best_H_to_map = H_cand_norm
                                    best_anchor = idx

                if best_H_to_map is not None:
                    print(f"  Image {i} placed (anchor={best_anchor}, inliers={max_inliers}, links={len(valid_anchor_links)})")
                    placed_indices.append(i)
                    placed_info[i] = {"H": best_H_to_map}
                    unplaced.remove(i)
                    placed_in_pass += 1
                    _grid_add(placed_grid, i, positions[i], cell_size)
                    valid_anchor_links.sort(key=lambda x: x[2], reverse=True)
                    for anc_idx, anc_H_rel, anc_inl in valid_anchor_links[:MAX_LINKS_PER_IMAGE]:
                        placement_links.append((i, anc_idx, anc_H_rel, anc_inl))
                    _report("placing", len(placed_indices), num_images)
                    if i < 10 or placed_in_pass % preview_every == 0:
                        _save_preview(blend_images, placed_indices, placed_info, preview_path)

            if placed_in_pass == 0:
                print("No more images could be linked. Terminating passes.")
                break
            print(f"Finished Pass {pass_num}: placed {placed_in_pass} images.")
            pass_num += 1

        # GPS fallback for remaining unplaced
        if unplaced:
            print(f"GPS fallback for {len(unplaced)} remaining images...")
            for i in sorted(unplaced):
                nearest, _ = _nearest_placed(i, placed_indices, positions)
                if nearest is not None:
                    exp_dx, exp_dy = _get_gps_pixel_delta(coordinates[nearest], coordinates[i],
                                                          ref_lat, PPM)
                    T = np.array([[1, 0, exp_dx], [0, 1, exp_dy], [0, 0, 1]], dtype=np.float64)
                    placed_H = placed_info[nearest]["H"].dot(T)
                else:
                    placed_H = np.eye(3, dtype=np.float64)
                placed_indices.append(i)
                placed_info[i] = {"H": placed_H, "pos": positions[i], "gps_fallback": True}
                print(f"  Image {i} placed by GPS fallback.")
                _report("placing", len(placed_indices), num_images)
        _save_preview(blend_images, placed_indices, placed_info, preview_path)

        # --- GLOBAL POSE-GRAPH REFINEMENT + PARALLEL CROSS-LEG LOOP CLOSURE ---
        _report("refining", None, None)
        print(f"Refining poses globally with {len(placement_links)} placement constraints...")
        avg_delta = _refine_poses_global(
            images, placed_indices, placed_info, placement_links,
            coordinates, ref_lat, PPM, gps_weight=gps_weight,
        )
        print(f"  Global pose-graph pass 1 complete (avg delta={avg_delta:.4f})")

        # Discover cross-leg loop closures between spatially overlapping non-adjacent images
        existing_pairs = {(min(a, b), max(a, b)) for (a, b, _, _) in placement_links}
        active_for_lc = [
            idx for idx in placed_indices
            if idx in placed_info and not placed_info[idx].get("gps_fallback", False)
        ]
        solved_centers = {}
        for idx in active_for_lc:
            h_i, w_i = images[idx].shape[:2]
            c_pt = cv2.perspectiveTransform(
                np.float32([[[w_i * 0.5, h_i * 0.5]]]), placed_info[idx]["H"]
            )[0][0]
            solved_centers[idx] = c_pt

        lc_jobs = []
        for ii, i in enumerate(active_for_lc):
            h_i, w_i = images[i].shape[:2]
            max_sep_px = 0.85 * max(h_i, w_i)
            cands = []
            for j in active_for_lc[ii + 1 :]:
                if abs(i - j) < 3 or (min(i, j), max(i, j)) in existing_pairs:
                    continue
                d_px = float(np.linalg.norm(solved_centers[i] - solved_centers[j]))
                if d_px < max_sep_px:
                    cands.append((d_px, j))
            cands.sort(key=lambda x: x[0])
            for _, j in cands[:LOOP_CLOSURE_MAX_NEIGHBORS]:
                pair_key = (min(i, j), max(i, j))
                if pair_key not in existing_pairs:
                    existing_pairs.add(pair_key)
                    lc_jobs.append((i, j))

        def _check_lc_pair(pair):
            i, j = pair
            h_i, w_i = images[i].shape[:2]
            kp_s_i, des_s_i = img_features[i][0], img_features[i][1]
            kp_s_j, des_s_j = img_features[j][0], img_features[j][1]
            cand = _try_link_candidate(
                i, j, h_i, w_i,
                kp_s_i, des_s_i, kp_s_j, des_s_j,
                _thread_sift_matcher(), RATIO_TEST, LOOP_CLOSURE_MIN_INLIERS, is_float=True,
            )
            if cand is None:
                return None
            _, H_rel, inl = cand
            # Stricter geometry checks for cross-leg loop closures so repetitive terrain
            # cannot inject false scale/rotation constraints into the pose graph.
            area_r = _homography_area_ratio(H_rel, w_i, h_i)
            if not (0.75 <= area_r <= 1.33):
                return None
            rot_d = abs(np.degrees(np.arctan2(H_rel[1, 0], H_rel[0, 0])))
            if rot_d > 12.0:
                return None
            pred_c = cv2.perspectiveTransform(
                np.float32([[[w_i * 0.5, h_i * 0.5]]]), placed_info[j]["H"].dot(H_rel)
            )[0][0]
            if float(np.linalg.norm(pred_c - solved_centers[i])) > 0.35 * max(h_i, w_i):
                return None
            return (i, j, H_rel, inl)

        new_lc_links = 0
        if lc_jobs:
            for res in match_pool.map(_check_lc_pair, lc_jobs):
                if res is not None:
                    placement_links.append(res)
                    new_lc_links += 1

        if new_lc_links > 0:
            avg_delta2 = _refine_poses_global(
                images, placed_indices, placed_info, placement_links,
                coordinates, ref_lat, PPM, gps_weight=gps_weight,
            )
            print(
                f"  Loop-closure pass added {new_lc_links} cross-leg link(s) "
                f"(avg delta={avg_delta2:.4f})"
            )
        else:
            print("  Loop-closure pass: 0 additional cross-leg links needed.")

        # --- GPS FALLBACK RE-ALIGNMENT (pick BEST neighbor, not first!) ---
        print("Attempting re-alignment of GPS fallback images...")
        gps_fallbacks = [idx for idx in placed_indices
                         if placed_info.get(idx, {}).get("gps_fallback", False)]
        MIN_LOCAL_INLIERS = 25
        realignment_edges = []  # (idx, j) from successful GPS re-alignment
        for idx in gps_fallbacks:
            # Prefer non-fallback neighbors slightly when sorting by distance
            neighs = sorted(
                [(j, np.hypot(positions[idx][0] - positions[j][0],
                              positions[idx][1] - positions[j][1]))
                 for j in placed_indices if j != idx],
                key=lambda x: x[1]
            )[:6]
            h_idx, w_idx = images[idx].shape[:2]
            feat_idx = img_features[idx]
            kp_s_new, des_s_new = feat_idx[0], feat_idx[1]

            def _eval_realign(j):
                kp_s_ref, des_s_ref = img_features[j][0], img_features[j][1]
                good = _knn_good_matches(_thread_sift_matcher(), des_s_new, des_s_ref, RATIO_TEST, is_float=True)
                use_akaze = False
                if len(good) < MIN_LOCAL_INLIERS:
                    kp_a_new, des_a_new = _ensure_akaze(feat_idx)
                    kp_a_ref, des_a_ref = _ensure_akaze(img_features[j])
                    good = _knn_good_matches(_thread_ham_matcher(), des_a_new, des_a_ref, AKAZE_RATIO_TEST, is_float=False)
                    use_akaze = True
                if len(good) < MIN_LOCAL_INLIERS:
                    return None
                if use_akaze:
                    kp_a_new, _ = _ensure_akaze(feat_idx)
                    kp_a_ref, _ = _ensure_akaze(img_features[j])
                    src_pts = np.float32([kp_a_new[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp_a_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                else:
                    src_pts = np.float32([kp_s_new[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp_s_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                M_sim, mask = cv2.estimateAffinePartial2D(
                    src_pts, dst_pts, method=cv2.RANSAC,
                    ransacReprojThreshold=RANSAC_REPROJ)
                if M_sim is None or mask is None:
                    return None
                inliers = int(mask.sum())
                if inliers < MIN_LOCAL_INLIERS:
                    return None
                H_rel = np.vstack([M_sim, [0, 0, 1]])
                if not (0.65 < _homography_area_ratio(H_rel, w_idx, h_idx) < 1.55):
                    return None
                rot_d = abs(np.degrees(np.arctan2(H_rel[1, 0], H_rel[0, 0])))
                if rot_d > 18.0:
                    return None
                return (inliers, j, H_rel)

            best_realign = None
            for res in match_pool.map(_eval_realign, [j for j, _ in neighs]):
                if res is not None:
                    if best_realign is None or res[0] > best_realign[0]:
                        best_realign = res

            if best_realign is not None:
                best_inl, j, H_rel = best_realign
                H_composed = placed_info[j]["H"].dot(H_rel)
                H_composed[2, 0] = 0.0
                H_composed[2, 1] = 0.0
                if abs(H_composed[2, 2]) > 1e-10:
                    H_composed /= H_composed[2, 2]
                placed_info[idx]["H"] = H_composed
                placed_info[idx].pop("gps_fallback", None)
                print(f"  Re-aligned GPS fallback {idx} to neighbor {j} (inliers={best_inl})")
                realignment_edges.append((idx, j))

        # --- BRIDGE MATCHING (pick BEST valid bridge + stricter scale/rotation guard) ---
        all_edges = [(i, j) for (i, j, _, _) in placement_links] + realignment_edges
        adj = {i: set() for i in placed_indices}
        for a, b in all_edges:
            if a in adj and b in adj:
                adj[a].add(b)
                adj[b].add(a)

        components = _connected_components(placed_indices, adj)
        main_comp = set(components[0]) if components else set()
        if components:
            print(
                "Connectivity components: "
                + ", ".join(f"{len(comp)}:{comp}" for comp in components)
            )
            if 0 not in main_comp:
                print(
                    f"  Main component selected by size does not contain image 0; "
                    f"image 0 component size={next((len(c) for c in components if 0 in c), 0)}"
                )

        secondary_all = [i for i in placed_indices if i not in main_comp]
        unresolved_secondary_components = []
        if not ENABLE_BRIDGE_MATCHING:
            if secondary_all:
                print(
                    f"Bridge matching disabled: keeping {len(secondary_all)} image(s) "
                    "outside main component for harsh-break filtering."
                )
            secondary_all = []
        if secondary_all:
            print(f"Bridge matching: {len(secondary_all)} images outside main component...")
            sec_components = [comp for comp in components if not set(comp).issubset(main_comp)]

            BRIDGE_RADIUS_M = NEIGHBOR_RADIUS_M * 3.0
            BRIDGE_MIN_INLIERS = 35
            BRIDGE_MAX_SCALE_C = 1.45  # reject implausible scale warps (>45% shrink/stretch)

            for comp_idx, sec_comp in enumerate(sec_components):
                sec_set = set(sec_comp)
                bridge_candidates = []
                for b in sec_comp:
                    for a in main_comp:
                        dist = np.hypot(positions[b][0] - positions[a][0],
                                        positions[b][1] - positions[a][1])
                        if dist < BRIDGE_RADIUS_M:
                            bridge_candidates.append((a, b, dist))
                bridge_candidates.sort(key=lambda x: x[2])
                print(
                    f"  Secondary component {comp_idx}: size={len(sec_comp)}, "
                    f"images={sec_comp}, bridge candidates={len(bridge_candidates)}"
                )

                reject_counts = {
                    "no_descriptors": 0,
                    "few_matches": 0,
                    "few_inliers": 0,
                    "bad_area": 0,
                    "bad_rot": 0,
                    "singular": 0,
                    "bad_scale": 0,
                }
                best_attempt = None
                best_bridge = None  # (inliers, a, b, C, scale_C)

                def _eval_bridge(ab):
                    a, b = ab
                    kp_s_a, des_s_a = img_features[a][0], img_features[a][1]
                    kp_s_b, des_s_b = img_features[b][0], img_features[b][1]
                    good = []
                    use_akaze = False
                    if des_s_a is not None and des_s_b is not None:
                        good = _knn_good_matches(_thread_sift_matcher(), des_s_b, des_s_a, RATIO_TEST, is_float=True)
                    if len(good) < BRIDGE_MIN_INLIERS:
                        kp_a_a, des_a_a = _ensure_akaze(img_features[a])
                        kp_a_b, des_a_b = _ensure_akaze(img_features[b])
                        if des_a_a is not None and des_a_b is not None:
                            good = _knn_good_matches(_thread_ham_matcher(), des_a_b, des_a_a, AKAZE_RATIO_TEST, is_float=False)
                            use_akaze = True
                    if len(good) < BRIDGE_MIN_INLIERS:
                        reason = "no_descriptors" if (des_s_a is None or des_s_b is None) else "few_matches"
                        return ("reject", reason, (len(good), a, b, 0, None))
                    if use_akaze:
                        kp_a_a, _ = _ensure_akaze(img_features[a])
                        kp_a_b, _ = _ensure_akaze(img_features[b])
                        src_pts = np.float32([kp_a_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                        dst_pts = np.float32([kp_a_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    else:
                        src_pts = np.float32([kp_s_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                        dst_pts = np.float32([kp_s_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    M_sim, mask = cv2.estimateAffinePartial2D(
                        src_pts, dst_pts, method=cv2.RANSAC,
                        ransacReprojThreshold=RANSAC_REPROJ)
                    inliers = int(mask.sum()) if mask is not None else 0
                    attempt = (len(good), a, b, inliers, "AKAZE" if use_akaze else "SIFT")
                    if M_sim is None or mask is None or inliers < BRIDGE_MIN_INLIERS:
                        return ("reject", "few_inliers", attempt)
                    H_rel = np.vstack([M_sim, [0, 0, 1]])
                    h_b, w_b = images[b].shape[:2]
                    if not (0.5 < _homography_area_ratio(H_rel, w_b, h_b) < 2.0):
                        return ("reject", "bad_area", attempt)
                    rot_d = abs(np.degrees(np.arctan2(H_rel[1, 0], H_rel[0, 0])))
                    if rot_d > 20.0:
                        return ("reject", "bad_rot", attempt)
                    new_H_b = placed_info[a]["H"].dot(H_rel)
                    new_H_b[2, 0] = 0.0
                    new_H_b[2, 1] = 0.0
                    if abs(new_H_b[2, 2]) > 1e-10:
                        new_H_b /= new_H_b[2, 2]
                    old_H_b = placed_info[b]["H"]
                    try:
                        C = new_H_b.dot(np.linalg.inv(old_H_b))
                    except np.linalg.LinAlgError:
                        return ("reject", "singular", attempt)
                    C[2, 0] = 0.0
                    C[2, 1] = 0.0
                    if abs(C[2, 2]) > 1e-10:
                        C /= C[2, 2]
                    scale_C = float(np.linalg.norm(C[:2, 0]))
                    if not (1.0 / BRIDGE_MAX_SCALE_C < scale_C < BRIDGE_MAX_SCALE_C):
                        return ("reject", "bad_scale", attempt)
                    return ("ok", (inliers, a, b, C, scale_C), attempt)

                top_bridge_pairs = [(a, b) for a, b, _ in bridge_candidates[:24]]
                for status, payload, attempt in match_pool.map(_eval_bridge, top_bridge_pairs):
                    if best_attempt is None or attempt[3] > best_attempt[3] or (attempt[3] == best_attempt[3] and attempt[0] > best_attempt[0]):
                        best_attempt = attempt
                    if status == "reject":
                        reject_counts[payload] += 1
                    else:
                        if best_bridge is None or payload[0] > best_bridge[0]:
                            best_bridge = payload

                if best_bridge is not None:
                    inliers, a, b, C, scale_C = best_bridge
                    print(f"  Bridge (comp {comp_idx}): img {b} -> img {a}, "
                          f"inliers={inliers}, scale_C={scale_C:.3f}")
                    main_comp.update(sec_set)
                    for i in sec_comp:
                        H_new = C.dot(placed_info[i]["H"])
                        H_new[2, 0] = 0.0
                        H_new[2, 1] = 0.0
                        if abs(H_new[2, 2]) > 1e-10:
                            H_new /= H_new[2, 2]
                        placed_info[i]["H"] = H_new
                else:
                    print(f"  No bridge for secondary component {comp_idx} "
                          f"({len(sec_comp)} images)")
                    print(f"    Bridge reject summary: {reject_counts}")
                    if best_attempt is not None:
                        good_n, a, b, inliers, method = best_attempt
                        print(
                            f"    Best bridge attempt: img {b} -> img {a}, "
                            f"method={method}, matches={good_n}, inliers={inliers}"
                        )
                    unresolved_secondary_components.append(sec_comp)
    finally:
        match_pool.shutdown(wait=True)

    # Remove GPS-fallback artifacts using a harsh-break detector instead of
    # forcing explicit bridge connections across disconnected components.
    unresolved_secondary = [
        idx for comp in unresolved_secondary_components for idx in comp
    ]
    _apply_harsh_break_removal(
        images, placed_indices, placed_info,
        extra_indices=unresolved_secondary,
        remove_extra_on_insufficient_overlap=True,
    )
    for comp in unresolved_secondary_components:
        remaining = [idx for idx in comp if idx in placed_indices]
        if remaining:
            _remove_indices(
                placed_indices, placed_info, remaining,
                "unresolved secondary component"
            )

    # Remove oblique GPS fallbacks
    ROT_DELETE_DEG = 12.0
    for idx in list(placed_indices):
        info = placed_info.get(idx, {})
        if not info.get("gps_fallback", False):
            continue
        try:
            lin = info["H"][:2, :2]
            rot_deg = abs(np.degrees(np.arctan2(lin[1, 0], lin[0, 0])))
            avg_scale = (np.linalg.norm(lin[:, 0]) + np.linalg.norm(lin[:, 1])) / 2.0
            ortho_err = np.linalg.norm(lin.T.dot(lin) - np.eye(2) * avg_scale ** 2)
            if rot_deg > ROT_DELETE_DEG or ortho_err > 0.6:
                print(f"  Removing oblique GPS fallback {idx} (rot={rot_deg:.1f} deg)")
                placed_indices.remove(idx)
                placed_info.pop(idx, None)
        except Exception:
            continue

    if skip_assembly:
        return None, placed_indices, placed_info

    # --- SSIM seam consistency diagnostic ---
    compute_seam_ssim(images, placed_indices, placed_info, positions)

    # No per-unit progress past this point: _assemble_blended_map builds its
    # Laplacian pyramids over the whole placed set and yields pixels only at
    # the end, so this phase is genuinely indeterminate rather than being
    # reported as a fake percentage.
    _report("blending", None, None)
    print("Assembling final map...")
    canvas = _assemble_blended_map(blend_images, placed_indices, placed_info)
    return canvas, placed_indices, placed_info


# ---------------------------------------------------------------------------
# SSIM seam consistency diagnostic
# ---------------------------------------------------------------------------

def compute_seam_ssim(images, placed_indices, placed_info, positions, sample_pairs=50):
    """
    Diagnostic: compute SSIM over overlapping image pairs and print a summary.
    Does not affect stitching output.
    """
    SEAM_MAX_DIM = 800
    results = []
    pairs_checked = 0

    for ii in range(len(placed_indices)):
        if pairs_checked >= sample_pairs:
            break
        i = placed_indices[ii]
        for jj in range(ii + 1, len(placed_indices)):
            if pairs_checked >= sample_pairs:
                break
            j = placed_indices[jj]
            dist = np.hypot(positions[i][0] - positions[j][0],
                            positions[i][1] - positions[j][1])
            if dist > NEIGHBOR_RADIUS_M:
                continue
            pairs_checked += 1

            img1, img2 = images[i], images[j]
            try:
                H_ij = np.linalg.inv(placed_info[i]["H"]).dot(placed_info[j]["H"])
            except np.linalg.LinAlgError:
                continue

            h, w = img1.shape[:2]
            scale = min(1.0, SEAM_MAX_DIM / max(h, w))
            if scale < 1.0:
                img1s = cv2.resize(img1, None, fx=scale, fy=scale)
                img2s = cv2.resize(img2, None, fx=scale, fy=scale)
                S = np.diag([scale, scale, 1.0])
                H_s = S.dot(H_ij).dot(np.linalg.inv(S))
                h, w = img1s.shape[:2]
            else:
                img1s, img2s, H_s = img1, img2, H_ij

            try:
                warped2 = cv2.warpPerspective(img2s, np.linalg.inv(H_s), (w, h))
            except Exception:
                continue

            g1 = cv2.cvtColor(img1s, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g2 = cv2.cvtColor(warped2, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mask = (g1 > 5) & (g2 > 5)
            if mask.sum() < 100:
                continue

            g1[~mask] = 0
            g2[~mask] = 0
            ksize, sigma = (11, 11), 1.5
            mu1 = cv2.GaussianBlur(g1, ksize, sigma)
            mu2 = cv2.GaussianBlur(g2, ksize, sigma)
            s1sq = cv2.GaussianBlur(g1 * g1, ksize, sigma) - mu1 * mu1
            s2sq = cv2.GaussianBlur(g2 * g2, ksize, sigma) - mu2 * mu2
            s12  = cv2.GaussianBlur(g1 * g2, ksize, sigma) - mu1 * mu2
            C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
            ssim_map = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / (
                (mu1 ** 2 + mu2 ** 2 + C1) * (s1sq + s2sq + C2) + 1e-12)
            ssim_val = float(np.mean(ssim_map[mask]))
            results.append((ssim_val, i, j))

    if results:
        results.sort()
        mean_ssim = sum(r[0] for r in results) / len(results)
        print(f"[SSIM] Checked {len(results)} pairs -- mean={mean_ssim:.3f}")
        print("[SSIM] Worst 5 pairs:")
        for ssim_val, i, j in results[:5]:
            print(f"  imgs {i}<->{j}: SSIM={ssim_val:.3f}")


def _compute_canvas_transform(images, placed_indices, placed_info):
    """Compute canvas transform used for overlap checks."""
    all_pts = []
    for idx in placed_indices:
        h, w = images[idx].shape[:2]
        pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
        all_pts.append(cv2.perspectiveTransform(pts, placed_info[idx]["H"]))
    all_pts = np.concatenate(all_pts, axis=0)
    all_pts = all_pts[np.isfinite(all_pts).all(axis=2).squeeze()]
    if len(all_pts) == 0:
        return None

    xmin, ymin = np.int32(np.clip(all_pts.min(axis=0).ravel() - 0.5, -1e7, 1e7))
    xmax, ymax = np.int32(np.clip(all_pts.max(axis=0).ravel() + 0.5, -1e7, 1e7))
    raw_w = int(xmax - xmin)
    raw_h = int(ymax - ymin)
    if raw_w <= 0 or raw_h <= 0:
        return None

    scale = min(1.0, MAX_CANVAS_DIM / raw_w, MAX_CANVAS_DIM / raw_h)
    canvas_w = max(1, int(raw_w * scale))
    canvas_h = max(1, int(raw_h * scale))
    T = np.array(
        [[scale, 0, -xmin * scale], [0, scale, -ymin * scale], [0, 0, 1]],
        dtype=np.float64,
    )
    return T, canvas_w, canvas_h


def _apply_harsh_break_removal(
    images,
    placed_indices,
    placed_info,
    extra_indices=None,
    remove_extra_on_insufficient_overlap=False,
):
    """Remove GPS fallbacks and unresolved component images that disagree with background."""
    if not placed_indices:
        return

    extra_indices = set(extra_indices or [])
    for pass_num in range(1, HARSH_BREAK_MAX_PASSES + 1):
        candidates = []
        seen = set()
        for idx in placed_indices:
            if placed_info.get(idx, {}).get("gps_fallback", False):
                candidates.append((idx, "GPS", False))
                seen.add(idx)
        for idx in placed_indices:
            if idx in extra_indices and idx not in seen:
                candidates.append((idx, "secondary", bool(remove_extra_on_insufficient_overlap)))
                seen.add(idx)

        if not candidates:
            print("Harsh-break: no GPS-fallback or unresolved secondary images remain.")
            return

        transform = _compute_canvas_transform(images, placed_indices, placed_info)
        if transform is None:
            return
        T, canvas_w, canvas_h = transform

        # Build background from non-GPS placements only.
        bg_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
        bg_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
        candidate_set = {idx for idx, _, _ in candidates}
        for idx in placed_indices:
            if idx in candidate_set:
                continue
            H_canvas = T.dot(placed_info[idx]["H"])
            warped = cv2.warpPerspective(
                images[idx], H_canvas, (canvas_w, canvas_h),
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            warped_f = warped.astype(np.float32)
            new_mask = np.any(warped > 10, axis=2)
            overlap = bg_mask & new_mask
            new_only = new_mask & ~bg_mask
            if np.any(overlap):
                bg_canvas[overlap] = warped_f[overlap]
            if np.any(new_only):
                bg_canvas[new_only] = warped_f[new_only]
            bg_mask |= new_mask
        bg_gray = cv2.cvtColor(
            np.clip(bg_canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
        ).astype(np.float32)

        to_remove = []
        print(
            f"Harsh-break pass {pass_num}: checking {len(candidates)} candidate image(s)..."
        )
        for idx, label, remove_on_insufficient in candidates:
            H_canvas = T.dot(placed_info[idx]["H"])
            warped = cv2.warpPerspective(
                images[idx], H_canvas, (canvas_w, canvas_h),
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            warped_mask = np.any(warped > 10, axis=2)
            n_image = int(np.sum(warped_mask))
            if n_image == 0:
                continue

            overlap = warped_mask & bg_mask
            n_overlap = int(np.sum(overlap))
            overlap_frac = n_overlap / max(1, n_image)
            if (
                overlap_frac < HARSH_BREAK_MIN_OVERLAP_FRAC
                or n_overlap < HARSH_BREAK_MIN_BOUNDARY_PX
            ):
                action = "REMOVE" if remove_on_insufficient else "keeping"
                print(
                    f"  Image {idx} [{label}]: insufficient overlap "
                    f"({overlap_frac:.0%}) -> {action}."
                )
                if remove_on_insufficient:
                    to_remove.append(idx)
                continue

            warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mean_diff = float(np.mean(np.abs(warped_gray[overlap] - bg_gray[overlap])))

            img_region = warped_gray.copy()
            bg_region = bg_gray.copy()
            img_region[~overlap] = 0
            bg_region[~overlap] = 0
            ksize, sigma = (11, 11), 1.5
            mu1 = cv2.GaussianBlur(img_region, ksize, sigma)
            mu2 = cv2.GaussianBlur(bg_region, ksize, sigma)
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            sigma1_sq = cv2.GaussianBlur(img_region * img_region, ksize, sigma) - mu1_sq
            sigma2_sq = cv2.GaussianBlur(bg_region * bg_region, ksize, sigma) - mu2_sq
            sigma12 = cv2.GaussianBlur(img_region * bg_region, ksize, sigma) - mu1_mu2
            c1 = (0.01 * 255.0) ** 2
            c2 = (0.03 * 255.0) ** 2
            ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
                (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
            )
            ssim_val = float(np.mean(ssim_map[overlap]))

            is_bad = (
                ssim_val < HARSH_BREAK_SSIM_THRESH
                or mean_diff > HARSH_BREAK_DIFF_THRESH
            )
            status = "REMOVE" if is_bad else "ok"
            print(
                f"  Image {idx} [{label}]: overlap={overlap_frac:.0%}, "
                f"diff={mean_diff:.1f}, ssim={ssim_val:.3f} -> {status}"
            )
            if is_bad:
                to_remove.append(idx)

        if not to_remove:
            print("Harsh-break: no additional GPS-fallback removals needed.")
            return

        for idx in to_remove:
            if idx in placed_indices:
                placed_indices.remove(idx)
            placed_info.pop(idx, None)
            extra_indices.discard(idx)
        print(f"Harsh-break: removed {len(to_remove)} image(s): {to_remove}")


# ---------------------------------------------------------------------------
# Assembly: Voronoi seam finding + Laplacian pyramid blending
# ---------------------------------------------------------------------------

def _tile_bounds_for_image(img_shape, H_canvas, canvas_w, canvas_h, margin=64, align=16):
    """Compute aligned (x1, y1, x2, y2) bounding box of a warped image on the canvas."""
    h, w = img_shape[:2]
    corners = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(corners, H_canvas).reshape(-1, 2)
    if not np.all(np.isfinite(dst)):
        return None
    x1 = (max(0, int(math.floor(float(dst[:, 0].min()))) - margin) // align) * align
    y1 = (max(0, int(math.floor(float(dst[:, 1].min()))) - margin) // align) * align
    x2 = min(canvas_w, ((int(math.ceil(float(dst[:, 0].max()))) + margin + align - 1) // align) * align)
    y2 = min(canvas_h, ((int(math.ceil(float(dst[:, 1].max()))) + margin + align - 1) // align) * align)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _warp_and_dist(args):
    """Warp one image into its tight bounding box and compute its coverage distance map."""
    i, img, H_canvas, canvas_w, canvas_h = args
    bounds = _tile_bounds_for_image(img.shape, H_canvas, canvas_w, canvas_h, margin=8, align=1)
    if bounds is None:
        return i, None, None
    x1, y1, x2, y2 = bounds
    tw, th = x2 - x1, y2 - y1
    T_shift = np.array([[1.0, 0.0, -x1], [0.0, 1.0, -y1], [0.0, 0.0, 1.0]], dtype=np.float64)
    warped = cv2.warpPerspective(img, T_shift.dot(H_canvas), (tw, th),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = np.any(warped > 10, axis=2).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return i, bounds, dist


def _warp_at_scale(args):
    """Warp an image + mask at a downsampled canvas scale, returning a cropped patch."""
    img, H_canvas, out_w, out_h, scale = args
    S = np.diag([scale, scale, 1.0])
    H_scaled = S.dot(H_canvas)
    warped = cv2.warpPerspective(
        img, H_scaled, (out_w, out_h),
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    mask = np.any(warped > 5, axis=2).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, None, None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return warped[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def _compute_overlap_gains(images, placed_indices, H_canvases,
                           canvas_w, canvas_h, gain_scale=GAIN_SCALE):
    """
    Compute per-image exposure gains from actual overlap geometry.

    Whole-image brightness is misleading for fields/roads because content differs
    image-to-image; OpenCV's gain compensator estimates gains from warped overlap
    regions, then we clamp to prevent visible over-correction.
    """
    n = len(placed_indices)
    fallback_gains = np.ones(n, dtype=np.float32)

    try:
        gain_w = max(1, int(canvas_w * gain_scale))
        gain_h = max(1, int(canvas_h * gain_scale))
        warp_args = [
            (images[idx], H_canvases[i], gain_w, gain_h, gain_scale)
            for i, idx in enumerate(placed_indices)
        ]
        warps, masks, regions = [], [], []
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
            for warped, mask, region in executor.map(_warp_at_scale, warp_args):
                warps.append(warped)
                masks.append(mask)
                regions.append(region)

        valid_ks = [k for k, warped in enumerate(warps) if warped is not None]
        if len(valid_ks) < 2:
            return fallback_gains

        src_list = [warps[k].astype(np.uint8) for k in valid_ks]
        mask_list = [masks[k] for k in valid_ks]
        corners = [(int(regions[k][0]), int(regions[k][1])) for k in valid_ks]

        try:
            compensator = cv2.detail.GainCompensator(1)
        except (AttributeError, TypeError):
            compensator = cv2.detail_GainCompensator(1)

        compensator.feed(
            corners,
            [cv2.UMat(src) for src in src_list],
            [cv2.UMat(mask) for mask in mask_list],
        )

        raw_gains = None
        try:
            raw_gains = np.asarray(compensator.gains(), dtype=np.float32).flatten()
        except (AttributeError, cv2.error, TypeError):
            raw_gains = None

        if raw_gains is None or len(raw_gains) != len(valid_ks):
            # Some OpenCV builds do not expose gains(); infer through apply().
            raw_gains = np.ones(len(valid_ks), dtype=np.float32)
            probe_base = 128
            for local_k, _orig_k in enumerate(valid_ks):
                probe = np.full((4, 4, 3), probe_base, dtype=np.uint8)
                probe_mask = np.full((4, 4), 255, dtype=np.uint8)
                try:
                    compensator.apply(local_k, corners[local_k], probe, probe_mask)
                    raw_gains[local_k] = float(np.mean(probe[:, :, 0])) / float(probe_base)
                except (cv2.error, Exception):
                    raw_gains[local_k] = 1.0

        gains = np.ones(n, dtype=np.float32)
        for local_k, orig_k in enumerate(valid_ks):
            gain = float(raw_gains[local_k])
            if not np.isfinite(gain) or gain <= 0:
                gain = 1.0
            gains[orig_k] = float(np.clip(gain, GAIN_CLIP[0], GAIN_CLIP[1]))
        return gains
    except Exception as exc:
        print(f"  GainCompensator failed ({exc}); leaving gains at 1.0.")
        return fallback_gains


def _vignette_erode_kernel(img_shape) -> Optional[np.ndarray]:
    """Return an erosion kernel (~21x21 on 1200px frames) that trims dark lens-vignetting rims."""
    min_dim = min(int(img_shape[0]), int(img_shape[1]))
    radius = min(10, max(0, int(round(min_dim * 0.011))))
    if radius <= 0:
        return None
    k = 2 * radius + 1
    return np.ones((k, k), dtype=np.uint8)


def _valid_photo_mask(img: np.ndarray, erode_k: Optional[np.ndarray]) -> np.ndarray:
    """Binary uint8 mask (0/255) of non-black photo pixels with optional vignette border trim."""
    raw = (np.any(img > 5, axis=2)).astype(np.uint8) * 255
    if erode_k is not None:
        eroded = cv2.erode(raw, erode_k)
        if np.any(eroded):
            return eroded
    return raw


def _build_voronoi_label_map(images, placed_indices, H_canvases, canvas_w, canvas_h) -> np.ndarray:
    """Fallback parallel distance-transform Voronoi seam assignment."""
    print(f"Computing Voronoi seam labels ({NUM_WORKERS} workers)...")
    label_map = np.full((canvas_h, canvas_w), -1, dtype=np.int32)
    dist_map = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    warp_args = [(i, images[idx], H_canvases[i], canvas_w, canvas_h)
                 for i, idx in enumerate(placed_indices)]

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for i, bounds, dist in executor.map(_warp_and_dist, warp_args):
            if bounds is None or dist is None:
                continue
            x1, y1, x2, y2 = bounds
            sub_dist = dist_map[y1:y2, x1:x2]
            update = dist > sub_dist
            sub_dist[update] = dist[update]
            label_map[y1:y2, x1:x2][update] = i
    return label_map


def _assemble_blended_map(images, placed_indices, placed_info):
    """
    Assemble photorealistic orthomosaic using:
    1. Vignette-safe border trim + downscaled tile warping (parallel)
    2. Per-channel RGB exposure compensation (ChannelsCompensator, GainCompensator fallback)
    3. Content-aware DP optimal seam finding (COLOR_GRAD, Voronoi fallback)
    4. 6-level tile-cropped parallel Laplacian pyramid blending
    """
    if not placed_indices:
        return None

    # Compute canvas bounds
    all_pts = []
    for idx in placed_indices:
        h, w = images[idx].shape[:2]
        pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
        all_pts.append(cv2.perspectiveTransform(pts, placed_info[idx]["H"]))
    all_pts = np.concatenate(all_pts)
    # Filter NaN/Inf from any degenerate homographies
    all_pts = all_pts[np.isfinite(all_pts).all(axis=2).squeeze()]
    if len(all_pts) == 0:
        return images[placed_indices[0]]
    xmin, ymin = np.int32(np.clip(all_pts.min(axis=0).ravel() - 0.5, -1e7, 1e7))
    xmax, ymax = np.int32(np.clip(all_pts.max(axis=0).ravel() + 0.5, -1e7, 1e7))

    canvas_w = int(xmax - xmin)
    canvas_h = int(ymax - ymin)
    if canvas_w <= 0 or canvas_h <= 0:
        return images[placed_indices[0]]

    scale = min(1.0, MAX_CANVAS_DIM / canvas_w, MAX_CANVAS_DIM / canvas_h)
    # Memory-adaptive scale: geometric pyramid sum (~4/3 of level 0) for 3ch + 1ch float32
    raw_w = int((xmax - xmin) * scale)
    raw_h = int((ymax - ymin) * scale)
    pyramid_factor = sum(0.25 ** lvl for lvl in range(LAPLACIAN_LEVELS))
    accum_bytes = raw_w * raw_h * pyramid_factor * 4 * 4  # 3ch + 1ch weight, float32
    if accum_bytes > BLEND_MEM_BUDGET:
        mem_scale = (BLEND_MEM_BUDGET / accum_bytes) ** 0.5
        scale *= mem_scale
    canvas_w = max(1, int((xmax - xmin) * scale))
    canvas_h = max(1, int((ymax - ymin) * scale))
    print(f"Canvas: {canvas_w}x{canvas_h} (scale={scale:.3f})")

    T = np.array([[scale, 0, -xmin * scale],
                  [0, scale, -ymin * scale],
                  [0, 0, 1]], dtype=np.float64)

    # Pre-compute canvas homographies for all images
    H_canvases = [T.dot(placed_info[idx]["H"]) for idx in placed_indices]
    n_placed = len(placed_indices)
    erode_kernels = [_vignette_erode_kernel(images[idx].shape) for idx in placed_indices]

    # --- Phase 1: Downscaled warps + Per-Channel RGB Gain + Content-Aware DP Seams ---
    seam_scale = min(float(SEAM_SCALE), float(SEAM_MAX_DIM) / max(1, canvas_w, canvas_h))
    # Avoid ultra-tiny downscales on small canvases (e.g. unit tests)
    if max(canvas_w, canvas_h) <= SEAM_MAX_DIM:
        seam_scale = max(seam_scale, min(1.0, 400.0 / max(1, canvas_w, canvas_h)))
    sw = max(1, int(round(canvas_w * seam_scale)))
    sh = max(1, int(round(canvas_h * seam_scale)))
    S_seam = np.diag([seam_scale, seam_scale, 1.0])

    def _warp_seam_one(i):
        idx = placed_indices[i]
        Hs = S_seam.dot(H_canvases[i])
        bounds = _tile_bounds_for_image(images[idx].shape, Hs, sw, sh, margin=2, align=1)
        if bounds is None:
            return i, None, None, None
        x1, y1, x2, y2 = bounds
        tw, th = x2 - x1, y2 - y1
        Ts = np.array([[1.0, 0.0, -x1], [0.0, 1.0, -y1], [0.0, 0.0, 1.0]], dtype=np.float64)
        im = images[idx]
        raw_mask = _valid_photo_mask(im, erode_kernels[i])
        w_im = cv2.warpPerspective(
            im, Ts.dot(Hs), (tw, th),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        w_m = cv2.warpPerspective(
            raw_mask, Ts.dot(Hs), (tw, th),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        w_m = (w_m > 127).astype(np.uint8) * 255
        if not np.any(w_m):
            return i, None, None, None
        return i, (x1, y1), w_im, w_m

    valid_is, corners_s, warps_s, masks_s = [], [], [], []
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for i, c_xy, w_im, w_m in executor.map(_warp_seam_one, range(n_placed)):
            if c_xy is not None:
                valid_is.append(i)
                corners_s.append(c_xy)
                warps_s.append(w_im)
                masks_s.append(w_m)

    # Per-channel RGB exposure compensation (ChannelsCompensator -> GainCompensator fallback)
    rgb_gains = [np.ones(3, dtype=np.float32) for _ in range(n_placed)]
    warps_s_gain = list(warps_s)
    if GAIN_COMPENSATION and len(valid_is) >= 2:
        print(f"Computing per-channel RGB gain compensation ({len(valid_is)} tiles, scale={seam_scale:.2f})...")
        compensator = None
        try:
            compensator = cv2.detail.ChannelsCompensator(1)
            compensator.feed(corners_s, [cv2.UMat(w) for w in warps_s], [cv2.UMat(m) for m in masks_s])
        except Exception:
            try:
                compensator = cv2.detail.GainCompensator(1)
                compensator.feed(corners_s, [cv2.UMat(w) for w in warps_s], [cv2.UMat(m) for m in masks_s])
            except Exception as exc:
                print(f"  Gain compensator unavailable ({exc}); leaving gains at 1.0.")
                compensator = None

        if compensator is not None:
            warps_s_gain = []
            for k, orig_i in enumerate(valid_is):
                wg = warps_s[k].copy()
                try:
                    compensator.apply(k, corners_s[k], wg, masks_s[k])
                except Exception:
                    pass
                warps_s_gain.append(wg)
                m = masks_s[k] > 0
                if np.any(m):
                    g = [
                        float(np.clip(
                            (float(np.mean(wg[:, :, ch][m])) + 1e-3)
                            / (float(np.mean(warps_s[k][:, :, ch][m])) + 1e-3),
                            GAIN_CLIP[0], GAIN_CLIP[1],
                        ))
                        for ch in range(3)
                    ]
                    rgb_gains[orig_i] = np.array(g, dtype=np.float32)
            all_g = np.array([rgb_gains[i] for i in valid_is], dtype=np.float32)
            print(f"  RGB gains range {float(all_g.min()):.3f}..{float(all_g.max()):.3f}")

    # Content-aware DP optimal seams on gain-matched RGB (falls back to Voronoi if unavailable)
    label_map = None
    feather_sigma = float(SEAM_FEATHER_SIGMA)
    if len(valid_is) >= 2:
        try:
            seam_finder_cls = getattr(cv2, "detail_DpSeamFinder", None)
            if seam_finder_cls is None:
                seam_finder_cls = getattr(cv2.detail, "DpSeamFinder", None)
            if seam_finder_cls is not None:
                print(f"Finding content-aware DP seams ({len(valid_is)} tiles)...")
                seam_masks_u = [cv2.UMat(m.copy()) for m in masks_s]
                warps_f32_u = [cv2.UMat(w.astype(np.float32)) for w in warps_s_gain]
                sf = seam_finder_cls("COLOR_GRAD")
                sf.find(warps_f32_u, corners_s, seam_masks_u)
                seam_masks_s = [u.get() for u in seam_masks_u]

                lm = np.full((canvas_h, canvas_w), -1, dtype=np.int32)
                for k, orig_i in enumerate(valid_is):
                    x1s, y1s = corners_s[k]
                    sm = seam_masks_s[k]
                    x1 = int(round(x1s / seam_scale))
                    y1 = int(round(y1s / seam_scale))
                    x2 = min(canvas_w, int(round((x1s + sm.shape[1]) / seam_scale)))
                    y2 = min(canvas_h, int(round((y1s + sm.shape[0]) / seam_scale)))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    sm_up = cv2.resize(sm, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                    lm[y1:y2, x1:x2][sm_up > 127] = orig_i
                if np.any(lm >= 0):
                    label_map = lm
        except Exception as exc:
            print(f"  DP seam finder failed ({exc}); falling back to Voronoi seams.")
            label_map = None
    elif len(valid_is) == 1:
        orig_i = valid_is[0]
        x1s, y1s = corners_s[0]
        sm = masks_s[0]
        x1 = int(round(x1s / seam_scale))
        y1 = int(round(y1s / seam_scale))
        x2 = min(canvas_w, int(round((x1s + sm.shape[1]) / seam_scale)))
        y2 = min(canvas_h, int(round((y1s + sm.shape[0]) / seam_scale)))
        label_map = np.full((canvas_h, canvas_w), -1, dtype=np.int32)
        if x2 > x1 and y2 > y1:
            sm_up = cv2.resize(sm, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            label_map[y1:y2, x1:x2][sm_up > 127] = orig_i

    if label_map is None:
        label_map = _build_voronoi_label_map(images, placed_indices, H_canvases, canvas_w, canvas_h)
        feather_sigma = float(VORONOI_FEATHER_SIGMA)

    # Free downscaled seam intermediates before allocating full pyramid
    del warps_s, warps_s_gain, masks_s

    # --- Phase 2: Cropped parallel Laplacian pyramid blend ---
    print(f"Building {LAPLACIAN_LEVELS}-level Laplacian pyramid accumulator ({NUM_WORKERS} workers, tile-cropped)...")

    # Determine global level shapes matching cv2.pyrDown
    level_shapes = []
    ch, cw = canvas_h, canvas_w
    for _ in range(LAPLACIAN_LEVELS):
        level_shapes.append((ch, cw))
        ch, cw = (ch + 1) // 2, (cw + 1) // 2

    accum = [np.zeros((*sh_l, 3), dtype=np.float32) for sh_l in level_shapes]
    weight_accum = [np.zeros(sh_l, dtype=np.float32) for sh_l in level_shapes]

    align = 1 << (LAPLACIAN_LEVELS - 1)
    tile_margin = max(64, align * 2)

    def _blend_one_tile(i):
        idx = placed_indices[i]
        bounds = _tile_bounds_for_image(
            images[idx].shape, H_canvases[i], canvas_w, canvas_h,
            margin=tile_margin, align=align,
        )
        if bounds is None:
            return None
        x1, y1, x2, y2 = bounds
        tw, th = x2 - x1, y2 - y1
        # Fast skip if seam assignment gave no pixels to this image
        seam_mask = (label_map[y1:y2, x1:x2] == i)
        if not np.any(seam_mask):
            return None

        T_shift = np.array([[1.0, 0.0, -x1], [0.0, 1.0, -y1], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_tile = T_shift.dot(H_canvases[i])
        im = images[idx]
        raw_m = _valid_photo_mask(im, erode_kernels[i])
        warped = cv2.warpPerspective(
            im, H_tile, (tw, th),
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(np.float32)
        w_valid = cv2.warpPerspective(
            raw_m, H_tile, (tw, th),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 127
        warped *= rgb_gains[i][None, None, :]

        seam_w = (seam_mask & w_valid).astype(np.float32)
        if not np.any(seam_w > 0):
            return None
        if feather_sigma > 0:
            seam_w = cv2.GaussianBlur(seam_w, (0, 0), feather_sigma)
        seam_w[~w_valid] = 0.0

        tile_shapes = []
        sh_h, sh_w = th, tw
        for _ in range(LAPLACIAN_LEVELS):
            tile_shapes.append((sh_h, sh_w))
            sh_h, sh_w = (sh_h + 1) // 2, (sh_w + 1) // 2

        lp = _build_laplacian_pyramid(warped, LAPLACIAN_LEVELS, tile_shapes)
        gp_w = _build_gaussian_pyramid(seam_w, LAPLACIAN_LEVELS, tile_shapes)
        weighted_lp = [lp[lvl] * gp_w[lvl][:, :, np.newaxis] for lvl in range(LAPLACIAN_LEVELS)]
        return (x1, y1, weighted_lp, gp_w)

    # Stream in small batches of NUM_WORKERS so peak RAM stays tiny while saturating CPU cores
    blended_cnt = 0
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for batch_start in range(0, n_placed, NUM_WORKERS):
            batch_ids = list(range(batch_start, min(batch_start + NUM_WORKERS, n_placed)))
            for tile_res in executor.map(_blend_one_tile, batch_ids):
                blended_cnt += 1
                if tile_res is not None:
                    x1, y1, weighted_lp, gp_w = tile_res
                    for lvl in range(LAPLACIAN_LEVELS):
                        gx = x1 >> lvl
                        gy = y1 >> lvl
                        gl_h, gl_w = level_shapes[lvl]
                        w_2d = gp_w[lvl]
                        lh = min(w_2d.shape[0], gl_h - gy)
                        lw = min(w_2d.shape[1], gl_w - gx)
                        if lh > 0 and lw > 0:
                            accum[lvl][gy : gy + lh, gx : gx + lw] += weighted_lp[lvl][:lh, :lw]
                            weight_accum[lvl][gy : gy + lh, gx : gx + lw] += w_2d[:lh, :lw]
                if blended_cnt % 50 == 0:
                    print(f"  Blended {blended_cnt}/{n_placed} images...")

    del label_map

    # Reconstruct from normalized Laplacian pyramid
    print("Reconstructing from pyramid...")
    result = accum[-1] / np.maximum(weight_accum[-1][:, :, np.newaxis], 1e-6)
    for lvl in range(LAPLACIAN_LEVELS - 2, -1, -1):
        th_l, tw_l = level_shapes[lvl]
        result = cv2.pyrUp(result, dstsize=(tw_l, th_l))
        norm = np.maximum(weight_accum[lvl][:th_l, :tw_l, np.newaxis], 1e-6)
        result += accum[lvl][:th_l, :tw_l] / norm

    filled = np.clip(result, 0, 255).astype(np.uint8)
    filled[weight_accum[0] <= 0.05] = 0
    return filled


def _build_laplacian_pyramid(img, levels, level_shapes):
    """Build Laplacian pyramid, forcing each level to match level_shapes."""
    gp = [img]
    for _ in range(1, levels):
        gp.append(cv2.pyrDown(gp[-1]))
    lp = []
    for lvl in range(levels - 1):
        th, tw = level_shapes[lvl]
        up = cv2.pyrUp(gp[lvl + 1], dstsize=(tw, th))
        lp.append(gp[lvl][:th, :tw] - up[:th, :tw])
    lp.append(gp[-1])
    return lp


def _build_gaussian_pyramid(img, levels, level_shapes):
    """Build Gaussian pyramid, forcing each level to match level_shapes."""
    gp = [img]
    for _ in range(1, levels):
        gp.append(cv2.pyrDown(gp[-1]))
    return [g[:level_shapes[lvl][0], :level_shapes[lvl][1]] for lvl, g in enumerate(gp)]


# ---------------------------------------------------------------------------
# Preview helper
# ---------------------------------------------------------------------------

def _save_preview(images, placed_indices, placed_info, preview_path=None):
    """Write an unblended composite of everything placed so far.

    Last-write-wins paste, downscaled to 1200px: visible seams and no exposure
    matching, which is the point - it is the "we are out of time, give me what
    you have" artifact, not a deliverable orthomosaic.

    Written to a temp file and renamed, because the dashboard polls this path
    and a half-written JPEG would decode as a broken image. A None path
    disables previews rather than dropping a file in the process CWD, which is
    what the old hardcoded relative filename did.
    """
    if preview_path is None or not placed_indices:
        return
    try:
        all_pts = []
        for idx in placed_indices:
            h, w = images[idx].shape[:2]
            pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
            all_pts.append(cv2.perspectiveTransform(pts, placed_info[idx]["H"]))
        all_pts = np.concatenate(all_pts)
        xmin, ymin = np.int32(all_pts.min(axis=0).ravel() - 0.5)
        xmax, ymax = np.int32(all_pts.max(axis=0).ravel() + 0.5)
        pw, ph = xmax - xmin, ymax - ymin
        p_scale = 1200.0 / max(pw, ph) if max(pw, ph) > 1200 else 1.0
        tw, th = max(1, int(pw * p_scale)), max(1, int(ph * p_scale))
        H_pre = np.array([[p_scale, 0, -xmin * p_scale],
                          [0, p_scale, -ymin * p_scale],
                          [0, 0, 1]])
        preview = np.zeros((th, tw, 3), dtype=np.uint8)
        for idx in placed_indices:
            H_c = H_pre.dot(placed_info[idx]["H"])
            warped = cv2.warpPerspective(images[idx], H_c, (tw, th))
            preview[np.any(warped > 10, axis=2)] = warped[np.any(warped > 10, axis=2)]
        preview_path = Path(preview_path)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the real image extension on the temp name: cv2.imwrite picks its
        # encoder from the extension, so a plain ".tmp" suffix makes it fail
        # with "could not find a writer for the specified extension".
        tmp = preview_path.with_name(preview_path.stem + ".tmp" + preview_path.suffix)
        if cv2.imwrite(str(tmp), preview):
            os.replace(tmp, preview_path)
        else:
            print(f"  [preview] cv2.imwrite returned False for {tmp}")
    except Exception as e:
        # Previews are best-effort, but a silent `pass` made a broken preview
        # indistinguishable from a run that had not reached one yet.
        print(f"  [preview] Failed to write {preview_path}: {e}")
