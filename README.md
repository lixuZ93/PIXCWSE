# SWOT-PIXC-WSE-Yellow-River

Core processing code accompanying the paper:

*Characterizing Relative Hydrological States in a Stable Main Channel Reach near the Yellow River Estuary Using SWOT Pixel Cloud Water Surface Elevation Observations.*

## Scripts

- `01_pixc_qc_and_wse_reconstruction.py`: PIXC quality control, fixed-bin WSE reconstruction, continuous valid-reach identification, and effective width estimation.
- `02_multi_overpass_section_selection.py`: Multi-overpass integration, coverage classification, representative section selection, and multi-section WSE, width, and slope calculation.

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

Required inputs:

- Spatially clipped SWOT L2_HR_PIXC NetCDF files.
- River centerline and channel mask shapefiles.
- A projected coordinate reference system with metre units.

Configure the input paths and processing parameters in both scripts, then run:

```bash
python 01_pixc_qc_and_wse_reconstruction.py
python 02_multi_overpass_section_selection.py
```

The default parameters correspond to the study described in the paper and can be adjusted for other river reaches. Spatial parameters must be consistent between the two scripts.

## Scope

This repository provides the core processing code. Raw datasets and additional experimental scripts are not included.

## Citation

Please cite the associated paper when using this code in academic research.
