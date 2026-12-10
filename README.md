# SWOT PIXC WSE Reconstruction

This repository provides the core processing scripts accompanying the paper:

**Characterizing Relative Hydrological States in a Stable Main Channel Reach near the Yellow River Estuary Using SWOT Pixel Cloud Water Surface Elevation Observations**

## Overview

The workflow reconstructs fixed-bin water surface elevation (WSE) and effective river width from SWOT L2_HR_PIXC observations, identifies continuous valid reaches, and integrates complete-coverage overpasses to select representative cross-sections and calculate adjacent-section slopes.

The default parameters correspond to the study reach near the Yellow River Estuary and can be adjusted for other river reaches.

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Input data

- Spatially clipped SWOT L2_HR_PIXC NetCDF files, organized by overpass.
- A river centerline shapefile in a projected coordinate reference system with metre units.
- A fixed channel mask shapefile with a defined coordinate reference system.

Example input structure:

```text
SWOT/
├── 001_172/
│   └── pixc_clip.nc
├── 002_172/
│   └── pixc_clip.nc
└── ...
```

Each overpass folder should contain `pixc_clip.nc` or a single unambiguous `pixc_clip*.nc` file. The folder name is used as the overpass identifier. The NetCDF `pixel_cloud` group must contain:

- `longitude`, `latitude`, `water_frac`, `classification`, `pixel_area`
- `height`, `geoid`, `solid_earth_tide`, `load_tide_fes`, `pole_tide`
- `dheight_dphase`, `phase_noise_std`
- `classification_qual`, `geolocation_qual`, `sig0_qual`

## Usage

### 1. PIXC quality control and fixed-bin reconstruction

Set `PASS_ROOT`, `CENTERLINE_SHP`, and `CHANNEL_MASK_SHP` at the top of `01_pixc_qc_and_wse_reconstruction.py`. Set `REVERSE_CENTERLINE` according to the centerline orientation.

```bash
python 01_pixc_qc_and_wse_reconstruction.py
```

Outputs:

- `qc_section_wse/section_obs.csv` within each processed overpass folder: bin-level WSE, width, spatial positions, and quality diagnostics.
- `qc_section_summary.csv` within `PASS_ROOT`: continuous valid-reach coverage by overpass.

### 2. Multi-overpass integration and section selection

Set `PASS_ROOT` and `OUT_DIR` in `02_multi_overpass_section_selection.py`. Keep `REACH_LEN_M`, `BIN_LEN_M`, `EDGE_DROP_BINS`, and the QC directory name consistent between the two scripts.

```bash
python 02_multi_overpass_section_selection.py
```

Outputs in `OUT_DIR`:

| File | Description |
| --- | --- |
| `coverage_summary.csv` | Continuous valid-reach length and coverage class |
| `full_coverage_observations.csv` | Bin-level observations from complete-coverage overpasses |
| `stable_bins.csv` | Candidate bins with repeated valid observations |
| `representative_sections.csv` | Selected cross-sections and their positions |
| `section_observations.csv` | Multi-section WSE, width, adjacent-section slope, and valid WSE counts |

With the default configuration, the 17.5 km study reach is divided into 500 m bins, with one bin excluded at each end. The resulting complete-coverage length is 16.5 km. The script classifies coverage as full (16.5 km), moderate (>10 and <16.5 km), or low (≤10 km). Only full-coverage overpasses are used for section selection. Adjust the coverage and section-selection thresholds for other study reaches.

In `section_observations.csv`, `Hk` and `Wk` denote WSE and width (m) at section `k`; `S{k1}_{k2}` denotes slope (m/m), calculated as the WSE at the section with the smaller along-centerline coordinate minus the WSE at the next section, divided by their along-centerline separation. `nH_valid` counts valid WSE observations. `t_utc` is populated when a supported timestamp is encoded in the overpass identifier; otherwise it is missing.

Existing CSVs at the output locations are overwritten. Overpasses skipped during initial PIXC screening do not produce new bin observation files; use a clean output/input workspace when comparing runs.

## Scope

This repository contains the core PIXC reconstruction and multi-section integration scripts only. Raw satellite data, channel geometries, gauge data, state-classification scripts, sensitivity experiments, uncertainty-propagation analyses, and figure-generation scripts are not included. The repository is not a complete reproduction package for all results in the paper.

## Citation

If you use this code in research, please cite the accompanying paper identified above.

## License

See `LICENSE` for the applicable software license.
