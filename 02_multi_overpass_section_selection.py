# -*- coding: utf-8 -*-
"""Multi-overpass integration and representative section selection.

Companion code for:
Characterizing Relative Hydrological States in a Stable Main Channel Reach
near the Yellow River Estuary Using SWOT Pixel Cloud Water Surface Elevation
Observations.

Inputs: section_obs.csv files from the PIXC reconstruction script.
Outputs: coverage, full-coverage observations, stable bins, selected sections,
         and multi-section WSE, width and slope observations.
Dependencies: numpy, pandas.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

# Input and output paths
PASS_ROOT = r"path/to/SWOT"
OUT_DIR = r"path/to/summary_tables"
QC_DIRNAME = "qc_section_wse"

# Spatial framework (match the PIXC reconstruction script)
REACH_LEN_M = 17_500.0
BIN_LEN_M = 500.0
EDGE_DROP_BINS = 1

# Coverage classification
FULL_COVERAGE_KM = (int(round(REACH_LEN_M / BIN_LEN_M)) - 2 * EDGE_DROP_BINS) * BIN_LEN_M / 1000.0
MID_MIN_KM = 10.0
COVERAGE_ATOL = 1e-6

# Section-level quality control
MIN_N_CORE_KEEP = 15
MAX_WSE_MAD = 0.25
MAX_ABS_RESID = 0.50
MIN_WIDTH_M = 200
MAX_WIDTH_M = 1000

# Representative section selection
MIN_PRESENCE = 12
K_SECTIONS = 6
MIN_SPACING_M = 2000

REQUIRED_COLUMNS = [
    "overpass_id", "bin_id", "s_center_m", "in_run", "n_core_keep",
    "wse_wmean", "wse_mad", "wse_resid", "width_total_m",
]


def parse_overpass_time(overpass_id):
    """Extract UTC time when encoded in the overpass ID; otherwise return NaT."""
    for pattern, fmt in [
        (r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", None),
        (r"\d{8}T\d{6}Z", None),
        (r"\d{8}[_-]\d{6}", "%Y%m%d%H%M%S"),
        (r"\d{8}", "%Y%m%d"),
    ]:
        match = re.search(pattern, overpass_id)
        if match:
            value = match.group(0)
            if fmt == "%Y%m%d%H%M%S":
                value = value.replace("_", "")
            return pd.to_datetime(value, format=fmt, errors="coerce", utc=True)
    return pd.NaT


def load_observations():
    files = sorted(Path(PASS_ROOT).glob(f"*/{QC_DIRNAME}/section_obs.csv"))
    if not files:
        raise FileNotFoundError(f"No section_obs.csv files found in {PASS_ROOT}.")

    frames = []
    for file in files:
        df = pd.read_csv(file, dtype={"overpass_id": str}, encoding="utf-8-sig")
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{file}: missing columns {sorted(missing)}")
        frames.append(df)

    observations = pd.concat(frames, ignore_index=True)
    if observations.duplicated(["overpass_id", "bin_id"]).any():
        raise ValueError("Duplicate overpass/bin observations.")
    return observations.sort_values(["overpass_id", "s_center_m"]).reset_index(drop=True)


def summarize_and_classify_coverage(observations):
    """Count bins in the longest valid reach, including zero-coverage passes."""
    counts = observations.loc[observations["in_run"] == 1].groupby("overpass_id")["bin_id"].nunique()
    cover = pd.DataFrame({"overpass_id": sorted(observations["overpass_id"].unique())})
    cover["nbins_in_run"] = cover["overpass_id"].map(counts).fillna(0).astype(int)
    cover["coverage_km"] = cover["nbins_in_run"] * (BIN_LEN_M / 1000.0)

    full = np.isclose(cover["coverage_km"], FULL_COVERAGE_KM, atol=COVERAGE_ATOL)
    mid = (cover["coverage_km"] > MID_MIN_KM) & (cover["coverage_km"] < FULL_COVERAGE_KM)
    cover["pass_class"] = pd.Categorical(
        np.select([full, mid], ["full", "moderate"], default="low"),
        categories=["full", "moderate", "low"], ordered=True,
    )
    cover = cover.sort_values(["pass_class", "coverage_km", "overpass_id"],
                              ascending=[True, False, True]).reset_index(drop=True)
    cover["pass_class"] = cover["pass_class"].astype(object)
    return cover


def screen_sections(observations):
    return observations.loc[
        (observations["in_run"] == 1)
        & (observations["n_core_keep"] >= MIN_N_CORE_KEEP)
        & (observations["wse_mad"] <= MAX_WSE_MAD)
        & (observations["wse_resid"].abs() <= MAX_ABS_RESID)
        & (observations["width_total_m"] >= MIN_WIDTH_M)
        & (observations["width_total_m"] <= MAX_WIDTH_M)
    ]


def select_stable_bins(screened):
    presence = screened.groupby(["bin_id", "s_center_m"])["overpass_id"].nunique()
    presence = presence.reset_index(name="presence")
    return presence.loc[presence["presence"] >= MIN_PRESENCE].sort_values("s_center_m").reset_index(drop=True)


def pick_sections(stable_bins):
    if stable_bins.empty:
        raise ValueError("No stable bins meet the section selection criteria.")

    s = stable_bins["s_center_m"].to_numpy()
    targets = np.linspace(s.min(), s.max(), K_SECTIONS)
    chosen = []
    last_s = -np.inf
    # Select the nearest eligible bin for each evenly spaced target.
    for target in targets:
        for j in np.argsort(np.abs(s - target)):
            if s[j] - last_s >= MIN_SPACING_M:
                chosen.append(j)
                last_s = s[j]
                break
        else:
            raise ValueError("Cannot select all representative sections with the required spacing.")

    sections = stable_bins.iloc[chosen].reset_index(drop=True)
    sections["k"] = np.arange(1, len(sections) + 1)
    return sections


def build_section_observations(screened, sections):
    df = screened.loc[screened["bin_id"].isin(sections["bin_id"])].copy()
    df["k"] = df["bin_id"].map(sections.set_index("bin_id")["k"])
    H = df.pivot_table(index="overpass_id", columns="k", values="wse_wmean", aggfunc="first")
    W = df.pivot_table(index="overpass_id", columns="k", values="width_total_m", aggfunc="first")

    out = pd.DataFrame(index=H.index).sort_index()
    out["t_utc"] = [parse_overpass_time(x) for x in out.index]
    for k in sections["k"]:
        out[f"H{k}"] = H.get(k)
        out[f"W{k}"] = W.get(k)

    # Adjacent-section slope (m/m), using fixed bin-center positions.
    for k1, k2, distance in zip(sections["k"].iloc[:-1], sections["k"].iloc[1:],
                                np.diff(sections["s_center_m"])):
        out[f"S{k1}_{k2}"] = (out[f"H{k1}"] - out[f"H{k2}"]) / distance

    out["nH_valid"] = out[[f"H{k}" for k in sections["k"]]].notna().sum(axis=1)
    return out.reset_index()


def main():
    observations = load_observations()
    coverage = summarize_and_classify_coverage(observations)
    full = observations.loc[observations["overpass_id"].isin(
        coverage.loc[coverage["pass_class"] == "full", "overpass_id"])]
    if full.empty:
        raise ValueError("No complete-coverage overpasses found.")

    screened = screen_sections(full)
    stable = select_stable_bins(screened)
    sections = pick_sections(stable)
    section_observations = build_section_observations(screened, sections)

    output = Path(OUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "coverage_summary.csv": coverage,
        "full_coverage_observations.csv": full,
        "stable_bins.csv": stable,
        "representative_sections.csv": sections,
        "section_observations.csv": section_observations,
    }.items():
        table.to_csv(output / name, index=False, encoding="utf-8-sig")

    print(coverage["pass_class"].value_counts().to_string())
    print(f"Selected {len(sections)} sections. Results saved to {output}.")


if __name__ == "__main__":
    main()
