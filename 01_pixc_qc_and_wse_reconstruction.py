# -*- coding: utf-8 -*-
"""SWOT PIXC quality control and fixed-bin WSE reconstruction.

Companion code for:
Characterizing Relative Hydrological States in a Stable Main Channel Reach
near the Yellow River Estuary Using SWOT Pixel Cloud Water Surface Elevation
Observations.

Inputs: Clipped SWOT L2_HR_PIXC files, river centerline, and channel mask.
Outputs: section_obs.csv and qc_section_summary.csv.
Dependencies: numpy, pandas, geopandas>=1.0, shapely>=2.0, netCDF4, pyproj.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, MultiLineString
import shapely
from netCDF4 import Dataset
from pyproj import Transformer

# Input and output paths
PASS_ROOT = r"path/to/SWOT"
CENTERLINE_SHP = r"path/to/centerline.shp"
CHANNEL_MASK_SHP = r"path/to/mask.shp"
OUT_DIRNAME = "qc_section_wse"

# Spatial framework
REVERSE_CENTERLINE = True  # Set according to the centerline orientation.
REACH_LEN_M = 17_500.0
BIN_LEN_M = 500.0
NBINS = int(round(REACH_LEN_M / BIN_LEN_M))
MASK_BUFFER_M = 20.0
SPATIAL_CHUNK_SIZE = 500_000
EDGE_DROP_BINS = 1

# Initial pixel screening
INITIAL_WF_MIN = 0.05
MIN_OVERPASS_PIXELS = 5000
DISTANCE_CAP_FACTOR = 1.5

# WSE pixel selection
CORE_DIST_M = 150.0
CORE_WF_MIN = 0.30
WSE_CLASSES = {4, 6, 7}
MIN_N_CORE = 15
MIN_GOOD_SUS_BIN = 10
MAD_Z = 3.0
MAX_WEIGHT = 1e8

# Bin-level quality control
WSE_MAD_MAX = 0.25
WSE_RESID_MAX = 0.50
FIT_ITERS = 3
FIT_CLIP = 1.0
MIN_RUN_KM = 3.0

# Effective width estimation
WIDTH_DIST_M = 300
WIDTH_QAREA_MAX = 1
WF_EDGE_MIN = 0.20
ALLOW_CLASS2_FOR_WIDTH = False

# area classification
OPEN_WATER_CLASSES = {4, 5, 7}
EDGE_WATER_CLASSES = {3, 6}


# quality flag decoding
def BIT(n: int) -> int:
    return 1 << n

CLASS_SUSPECT_MASK = (BIT(0) | BIT(1) | BIT(2) | BIT(3) | BIT(4) |
                      BIT(10) | BIT(11) | BIT(13) | BIT(14) | BIT(15))
CLASS_DEGRADED_MASK = (BIT(18) | BIT(19))
CLASS_BAD_MASK = (BIT(27) | BIT(29) | BIT(30) | BIT(31))

GEO_SUSPECT_MASK = (BIT(0) | BIT(1) | BIT(2) | BIT(3) | BIT(4) | BIT(5) | BIT(6) |
                    BIT(10) | BIT(12) | BIT(13) | BIT(14) | BIT(15))
GEO_DEGRADED_MASK = (BIT(19) | BIT(20) | BIT(21) | BIT(22) | BIT(23) | BIT(24))
GEO_BAD_MASK = (BIT(27) | BIT(28) | BIT(29) | BIT(30) | BIT(31))

SIG0_SUSPECT_MASK = (BIT(0) | BIT(1) | BIT(2) | BIT(3) |
                     BIT(10) | BIT(11) | BIT(13) | BIT(14) | BIT(15))
SIG0_DEGRADED_MASK = (BIT(18) | BIT(19) | BIT(20))
SIG0_BAD_MASK = (BIT(25) | BIT(26) | BIT(27) | BIT(29) | BIT(30) | BIT(31))

def _to_u32(arr) -> np.ndarray:
    a = np.asarray(arr)
    if not np.isfinite(a).all():
        raise ValueError("Missing quality flags among candidate pixels.")
    return a.astype(np.uint32, copy=False)

def _qual_to_state(q_u32: np.ndarray, suspect_mask: int, degraded_mask: int, bad_mask: int) -> np.ndarray:
    # 0=good, 1=suspect, 2=degraded, 3=bad
    state = np.zeros_like(q_u32, dtype=np.uint8)
    if suspect_mask:
        state[(q_u32 & np.uint32(suspect_mask)) != 0] = 1
    if degraded_mask:
        m = (q_u32 & np.uint32(degraded_mask)) != 0
        state[m] = np.maximum(state[m], 2)
    if bad_mask:
        m = (q_u32 & np.uint32(bad_mask)) != 0
        state[m] = 3
    return state

def compute_q_states(classification_qual, geolocation_qual, sig0_qual) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cq = _to_u32(classification_qual)
    gq = _to_u32(geolocation_qual)
    sq = _to_u32(sig0_qual)

    s_c = _qual_to_state(cq, CLASS_SUSPECT_MASK, CLASS_DEGRADED_MASK, CLASS_BAD_MASK)
    s_g = _qual_to_state(gq, GEO_SUSPECT_MASK, GEO_DEGRADED_MASK, GEO_BAD_MASK)
    s_s = _qual_to_state(sq, SIG0_SUSPECT_MASK, SIG0_DEGRADED_MASK, SIG0_BAD_MASK)

    # q_wse from geolocation, q_area from classification
    q_wse = s_g
    q_area = s_c
    q_sig0 = s_s
    return q_wse.astype(np.uint8), q_area.astype(np.uint8), q_sig0.astype(np.uint8)

# Utility functions
def pick_main_line(gdf: gpd.GeoDataFrame) -> LineString:
    gdf = gdf[gdf.geometry.notna()].copy()
    if len(gdf) == 0:
        raise ValueError("No valid centerline geometry.")
    gdf["__len__"] = gdf.geometry.length
    geom = gdf.sort_values("__len__", ascending=False).geometry.iloc[0]
    if isinstance(geom, MultiLineString):
        geom = max(list(geom.geoms), key=lambda x: x.length)
    if not isinstance(geom, LineString):
        raise TypeError(f"Expected a LineString, got {type(geom)}")
    return geom

def _to_np(a):
    """Preserve unmasked dtypes; represent masked values as NaN."""
    if np.ma.isMaskedArray(a) and np.ma.is_masked(a):
        if not np.issubdtype(a.dtype, np.inexact):
            a = a.astype(np.float64)
        return np.asarray(a.filled(np.nan))
    return np.asarray(a)

def find_pixc_clip_nc(overpass_dir: Path) -> Optional[Path]:
    p = overpass_dir / "pixc_clip.nc"
    if p.exists():
        return p
    # Accept an unambiguous clipped file, but never select arbitrarily.
    alternatives = sorted(overpass_dir.glob("pixc_clip*.nc"))
    if len(alternatives) > 1:
        raise ValueError(f"Multiple clipped PIXC files in {overpass_dir}")
    return alternatives[0] if alternatives else None

def mad(arr: np.ndarray) -> float:
    if arr.size == 0:
        return np.nan
    med = np.median(arr)
    return float(np.median(np.abs(arr - med)))

def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if m.sum() == 0:
        return np.nan
    return float(np.sum(w[m] * x[m]) / np.sum(w[m]))

def robust_line_fit(x: np.ndarray, y: np.ndarray, iters: int = 3, clip: float = 1.0) -> Tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    x0, y0 = x[m].astype(float), y[m].astype(float)
    if x0.size < 5:
        return np.nan, np.nan
    for _ in range(int(iters)):
        a, b = np.polyfit(x0, y0, 1)
        r = y0 - (a * x0 + b)
        mad_r = np.median(np.abs(r - np.median(r)))
        thr = max(float(clip), 3.0 * float(mad_r)) if np.isfinite(mad_r) else float(clip)
        keep = np.abs(r) <= thr
        if keep.sum() < 5:
            break
        x0, y0 = x0[keep], y0[keep]
    return float(a), float(b)

def longest_contiguous_run(mask: np.ndarray, min_len: int):
    """Return only the longest contiguous valid run if it meets min_len."""
    mask = np.asarray(mask, dtype=bool)
    n = mask.size
    keep = np.zeros(n, dtype=bool)

    best_start = None
    best_end = None
    best_len = 0

    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue

        j = i
        while j < n and mask[j]:
            j += 1

        run_len = j - i
        if run_len > best_len:
            best_start = i
            best_end = j
            best_len = run_len

        i = j

    if best_len >= int(min_len) and best_start is not None:
        keep[best_start:best_end] = True

    return keep

# PIXC reading and spatial operations
def read_pixel_cloud(nc_path: Path):
    with Dataset(str(nc_path), "r") as ds:
        if "pixel_cloud" not in ds.groups:
            raise ValueError(f"Missing /pixel_cloud group: {nc_path}")
        pc = ds.groups["pixel_cloud"]

        lon = _to_np(pc.variables["longitude"][:])
        lat = _to_np(pc.variables["latitude"][:])
        wf = _to_np(pc.variables["water_frac"][:])
        cls = _to_np(pc.variables["classification"][:])

        height = _to_np(pc.variables["height"][:])
        geoid = _to_np(pc.variables["geoid"][:])
        solid = _to_np(pc.variables["solid_earth_tide"][:])
        load = _to_np(pc.variables["load_tide_fes"][:])
        pole = _to_np(pc.variables["pole_tide"][:])

        dheight_dphase = _to_np(pc.variables["dheight_dphase"][:])
        phase_noise_std = _to_np(pc.variables["phase_noise_std"][:])
        classification_qual = _to_np(pc.variables["classification_qual"][:])
        geolocation_qual = _to_np(pc.variables["geolocation_qual"][:])
        sig0_qual = _to_np(pc.variables["sig0_qual"][:])
        pixel_area = _to_np(pc.variables["pixel_area"][:])

    # Geophysical corrections and phase-derived height uncertainty.
    wse = height - geoid - solid - load - pole
    sigma_h = np.abs(dheight_dphase) * phase_noise_std
    return (lon, lat, wf, cls, wse, sigma_h,
            classification_qual, geolocation_qual, sig0_qual,
            pixel_area)

def compute_s_dist_vectorized(x: np.ndarray, y: np.ndarray, centerline: LineString,
                              chunk: int = 500_000):
    """Along-centerline position and lateral distance in metres."""
    s = np.empty(x.size, dtype=np.float64)
    d = np.empty(x.size, dtype=np.float64)
    for i0 in range(0, x.size, chunk):
        i1 = min(x.size, i0 + chunk)
        pts = shapely.points(x[i0:i1], y[i0:i1])
        s[i0:i1] = shapely.line_locate_point(centerline, pts)
        d[i0:i1] = shapely.distance(pts, centerline)
    return s, d

def points_within_polygon(x: np.ndarray, y: np.ndarray, poly,
                          chunk: int = 500_000) -> np.ndarray:
    """Include points on the channel-mask boundary."""
    out = np.zeros(x.size, dtype=bool)
    for i0 in range(0, x.size, chunk):
        i1 = min(x.size, i0 + chunk)
        out[i0:i1] = shapely.covers(poly, shapely.points(x[i0:i1], y[i0:i1]))
    return out

# Main workflow
def main():
    pass_root = Path(PASS_ROOT)
    if not pass_root.exists():
        raise FileNotFoundError(PASS_ROOT)

    cl_gdf = gpd.read_file(CENTERLINE_SHP)
    if cl_gdf.crs is None:
        raise ValueError("Centerline CRS is undefined.")
    if not cl_gdf.crs.is_projected or not all(
        np.isclose(axis.unit_conversion_factor, 1.0)
        for axis in cl_gdf.crs.axis_info[:2]
    ):
        raise ValueError("Centerline CRS must be projected with metre units.")

    cl_line = pick_main_line(cl_gdf)
    if REVERSE_CENTERLINE:
        cl_line = LineString(list(cl_line.coords)[::-1])

    cl_crs = cl_gdf.crs

    ch = gpd.read_file(CHANNEL_MASK_SHP).to_crs(cl_crs)
    channel_geom = ch.geometry.union_all()
    if MASK_BUFFER_M != 0:
        channel_geom = channel_geom.buffer(float(MASK_BUFFER_M))
    if channel_geom.is_empty or channel_geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("A nonempty polygon channel mask is required.")

    transformer = Transformer.from_crs("EPSG:4326", cl_crs, always_xy=True)

    min_run_bins = max(1, int(round((MIN_RUN_KM * 1000.0) / BIN_LEN_M)))
    summary_rows = []

    bin_ids = np.arange(NBINS, dtype=np.int32)
    s_center = (bin_ids + 0.5) * BIN_LEN_M

    edge_drop_flag = np.zeros(NBINS, dtype=np.uint8)
    if EDGE_DROP_BINS > 0 and NBINS > 2 * EDGE_DROP_BINS:
        edge_drop_flag[:EDGE_DROP_BINS] = 1
        edge_drop_flag[-EDGE_DROP_BINS:] = 1

    overpass_dirs = sorted([p for p in pass_root.iterdir() if p.is_dir()])
    for odir in overpass_dirs:
        overpass_id = odir.name

        nc_path = find_pixc_clip_nc(odir)
        if nc_path is None:
            continue

        print(f"\n[QC] {overpass_id} <- {nc_path.name}")

        (lon, lat, wf, cls, wse, sigma_h,
         cq, gq, sq,
         pixel_area) = read_pixel_cloud(nc_path)

        # Initial pixel screening
        base = (
            np.isfinite(lon) & np.isfinite(lat) &
            np.isfinite(wf) & np.isfinite(cls) & np.isfinite(wse)
        )
        base &= (wf >= INITIAL_WF_MIN)

        idx = np.where(base)[0]
        n_base = int(idx.size)
        if n_base < MIN_OVERPASS_PIXELS:
            print(f"[WARN] base valid points too few: {n_base}, skip.")
            continue

        x, y = transformer.transform(lon[idx], lat[idx])
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        s, dist = compute_s_dist_vectorized(x, y, cl_line, chunk=SPATIAL_CHUNK_SIZE)

        wf_i = wf[idx]
        cls_i = cls[idx].astype(np.int16, copy=False)
        wse_i = wse[idx]
        sig_i = sigma_h[idx]
        cq_i = cq[idx]
        gq_i = gq[idx]
        sq_i = sq[idx]
        area_i = pixel_area[idx]

        # Decode sig0 quality for completeness; only WSE and area flags gate selection.
        q_wse, q_area, _ = compute_q_states(cq_i, gq_i, sq_i)

        # Exclude bad-quality pixels
        not_bad = (q_wse < 3) & (q_area < 3)

        (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i) = (
            a[not_bad] for a in (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i)
        )

        n_after_notbad = int(wse_i.size)
        if n_after_notbad < MIN_OVERPASS_PIXELS:
            print("[WARN] too few points after BAD drop, skip.")
            continue

        # Lateral distance screening
        hard_cap = dist <= max(WIDTH_DIST_M, CORE_DIST_M) * DISTANCE_CAP_FACTOR
        (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i) = (
            a[hard_cap] for a in (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i)
        )

        # Along-channel position screening
        valid_s = (s >= 0) & (s <= cl_line.length)
        (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i) = (
            a[valid_s] for a in (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i)
        )

        # Channel mask
        inside = points_within_polygon(x, y, channel_geom, chunk=SPATIAL_CHUNK_SIZE)

        (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i) = (
            a[inside] for a in (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i)
        )

        if s.size == 0:
            print("[WARN] no points after channel mask, skip.")
            continue

        # Fixed study reach
        in_reach = (s >= 0) & (s < REACH_LEN_M)
        (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i) = (
            a[in_reach] for a in (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i)
        )

        if s.size == 0:
            print("[WARN] no points within fixed reach, skip.")
            continue

        # Fixed-bin assignment
        bin_id = np.floor(s / BIN_LEN_M).astype(np.int32)
        valid_bin = (bin_id >= 0) & (bin_id < NBINS)

        (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i) = (
            a[valid_bin] for a in (s, dist, wf_i, cls_i, wse_i, sig_i, q_wse, q_area, x, y, area_i)
        )
        bin_id = bin_id[valid_bin]

        if s.size == 0:
            print("[WARN] no valid points after fixed bin assignment, skip.")
            continue

        nbins = NBINS

        # Initialize bin-level arrays
        n_core_pool = np.zeros(nbins, dtype=np.int32)

        n_core_keep = np.zeros(nbins, dtype=np.int32)

        wse_med = np.full(nbins, np.nan, dtype=np.float64)
        wse_mad = np.full(nbins, np.nan, dtype=np.float64)
        wse_wmean = np.full(nbins, np.nan, dtype=np.float64)
        wse_resid = np.full(nbins, np.nan, dtype=np.float64)

        s_repr = np.full(nbins, np.nan, dtype=np.float64)

        # WSE pixel selection and aggregation
        core_pool = (
            (dist <= CORE_DIST_M) &
            (wf_i >= CORE_WF_MIN) &
            np.isin(cls_i, list(WSE_CLASSES))
        )

        cb = bin_id[core_pool]
        cs_s = s[core_pool]
        cw = wse_i[core_pool]
        cs = sig_i[core_pool]
        cq_w = q_wse[core_pool]

        if cb.size > 0:
            order = np.argsort(cb)
            cb = cb[order]
            cs_s = cs_s[order]
            cw = cw[order]
            cs = cs[order]
            cq_w = cq_w[order]
            i = 0
            while i < cb.size:
                b = int(cb[i])
                j = i
                while j < cb.size and cb[j] == b:
                    j += 1
                k = b
                arr = cw[i:j]
                sig = cs[i:j]
                qst = cq_w[i:j]
                s_bin = cs_s[i:j]
                n_core_pool[k] = arr.size
                m_gs = (qst <= 1) & np.isfinite(arr) # good + suspect
                m_deg = (qst == 2) & np.isfinite(arr) # degraded
                cnt_gs = int(m_gs.sum())

                # Admit degraded pixels only when good/suspect support is insufficient.
                if cnt_gs >= MIN_GOOD_SUS_BIN:
                    use = m_gs
                else:
                    use = m_gs | m_deg

                arr_u = arr[use]
                sig_u = sig[use]
                s_u = s_bin[use]
                if arr_u.size == 0:
                    i = j
                    continue
                # Reject within-bin outliers using the unscaled MAD.
                med0 = np.median(arr_u)
                mad0 = mad(arr_u)
                if np.isfinite(mad0) and mad0 > 0:
                    keep = np.abs(arr_u - med0) <= (MAD_Z * mad0)
                    arr2 = arr_u[keep]
                    sig2 = sig_u[keep]
                    s2 = s_u[keep]
                else:
                    arr2 = arr_u
                    sig2 = sig_u
                    s2 = s_u
                n_core_keep[k] = int(arr2.size)
                if arr2.size > 0:
                    wse_med[k] = float(np.median(arr2))
                    wse_mad[k] = float(mad(arr2))
                    # Inverse-variance weights; retain the original median fallback.
                    w = np.zeros_like(sig2, dtype=np.float64)
                    ok = np.isfinite(sig2) & (sig2 > 0)
                    w[ok] = 1.0 / (sig2[ok] ** 2)
                    w = np.clip(w, 0, MAX_WEIGHT)
                    ww = weighted_mean(arr2.astype(np.float64), w.astype(np.float64))
                    wse_wmean[k] = ww if np.isfinite(ww) else wse_med[k]
                    if np.isfinite(w).any() and np.sum(w) > 0:
                        s_repr[k] = float(np.sum(w * s2) / np.sum(w))
                    else:
                        s_repr[k] = float(np.mean(s2))
                i = j

        # Bin-level quality control
        core_valid_before_run = (
            (n_core_keep >= MIN_N_CORE) &
            np.isfinite(wse_wmean) &
            np.isfinite(wse_mad) &
            (wse_mad <= WSE_MAD_MAX)
        )

        core_valid = core_valid_before_run.copy()

        x_m = s_center
        y_fit = wse_wmean
        fit_mask = core_valid & np.isfinite(y_fit)
        a, b = robust_line_fit(x_m[fit_mask], y_fit[fit_mask], iters=FIT_ITERS, clip=FIT_CLIP)
        if np.isfinite(a) and np.isfinite(b):
            y_pred = a * x_m + b
            wse_resid = y_fit - y_pred
            core_valid = core_valid & (np.abs(wse_resid) <= WSE_RESID_MAX)
        # Longest continuous valid reach
        # Trim edge bins before enforcing the minimum continuous length.
        core_valid_for_run = core_valid.copy()
        if EDGE_DROP_BINS > 0 and nbins > 2 * EDGE_DROP_BINS:
            core_valid_for_run[:EDGE_DROP_BINS] = False
            core_valid_for_run[-EDGE_DROP_BINS:] = False

        in_run = longest_contiguous_run(core_valid_for_run, min_len=min_run_bins)

        # Effective width estimation
        n_width = np.zeros(nbins, dtype=np.int32)

        width_total_m = np.full(nbins, np.nan, dtype=np.float64)

        open_water = set(OPEN_WATER_CLASSES)
        edge_water = set(EDGE_WATER_CLASSES)

        if ALLOW_CLASS2_FOR_WIDTH:
            edge_water.add(2)

        width_base_mask = (
            (dist <= WIDTH_DIST_M) &
            (q_area <= WIDTH_QAREA_MAX) &
            (
                np.isin(cls_i, list(open_water)) |
                (np.isin(cls_i, list(edge_water)) & (wf_i >= WF_EDGE_MIN))
            )
        )

        # Estimate width only within the longest valid WSE run.
        width_mask = width_base_mask & in_run[bin_id]

        w_bins = bin_id[width_mask]
        w_cls = cls_i[width_mask]
        w_wf = wf_i[width_mask]

        w_area = area_i[width_mask]

        pix_contrib_total = np.zeros_like(w_area, dtype=np.float64)

        # Full area for open-water pixels; water fraction for edge pixels.

        mask_t_open = np.isin(w_cls, list(open_water))
        pix_contrib_total[mask_t_open] = w_area[mask_t_open]

        mask_t_edge = np.isin(w_cls, list(edge_water))
        pix_contrib_total[mask_t_edge] = w_area[mask_t_edge] * w_wf[mask_t_edge]
        if w_bins.size > 0:
            order = np.argsort(w_bins)
            w_bins = w_bins[order]

            c_tot = pix_contrib_total[order]
            i = 0
            while i < w_bins.size:
                b = int(w_bins[i])
                j = i
                while j < w_bins.size and w_bins[j] == b:
                    j += 1
                k = b
                n_width[k] = j - i

                sum_a_total = float(np.sum(c_tot[i:j]))

                width_total_m[k] = sum_a_total / BIN_LEN_M
                i = j

        # Save bin observations
        out_dir = odir / OUT_DIRNAME
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame({
            "overpass_id": overpass_id,
            "bin_id": bin_ids,
            "s_center_m": s_center,
            "s_repr_m": s_repr,
            "core_valid": core_valid.astype(int),
            "in_run": in_run.astype(int),
            "edge_drop_flag": edge_drop_flag.astype(int),
            "n_core_pool": n_core_pool,
            "n_core_keep": n_core_keep,
            "wse_wmean": wse_wmean,
            "wse_med": wse_med,
            "wse_mad": wse_mad,
            "wse_resid": wse_resid,
            "n_width": n_width,
            "width_total_m": width_total_m,
        })

        df.to_csv(out_dir / "section_obs.csv", index=False, encoding="utf-8-sig")

        # Summarize overpass coverage
        coverage_km = float(df.loc[df["in_run"] == 1].shape[0] * BIN_LEN_M / 1000.0)
        summary_rows.append({
            "overpass_id": overpass_id,
            "nbins": int(nbins),
            "nbins_in_run": int(df["in_run"].sum()),
            "coverage_km": round(coverage_km, 3),
        })

        print(f"[OK] {overpass_id}: {coverage_km:.2f} km, {out_dir / 'section_obs.csv'}")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(pass_root / "qc_section_summary.csv", index=False, encoding="utf-8-sig")
        print(f"\n[DONE] summary -> {pass_root / 'qc_section_summary.csv'}")
    else:
        print("\n[DONE] no overpass processed (no pixc_clip.nc found).")

if __name__ == "__main__":
    main()