# P5 — software and reproduction tools

Version 1.0.1 · 3 December 2026

This repository contains the analysis code for: **Chance-Referenced Evaluation of Fixed EEG, EMG and Fusion Pipelines for Eleven-Class Cross-Subject Motor Imagery on Jeong2020**. The companion derived-data archive is a separate deposit and is required to run the cached-input/statistical reproduction. No raw EEG/EMG recordings are included.

## Reproduce

1. Install Python 3.12 and the pinned dependencies: `python -m pip install -r requirements.txt`.
2. Download and extract the companion **P5 derived-data** archive from its Zenodo record.
3. Run:

```bash
python reproduce_p5.py --data-dir /path/to/P5_derived_data_v1.0.1/Reproducibility --output-dir reproduction_output
python verify_release.py
```

The first command regenerates the outputs covered by the paper's stated reproducibility boundary. The second verifies this software release. Verify the data archive independently by running `python verify_data.py` in its extracted root.

## Scope

- **Software licence:** Apache-2.0 (`LICENSE`).
- **Derived-data licence:** see the separate data archive's `LICENSE` and `DATA_TERMS.md`.
- **No raw-data reproduction:** preprocessing from raw BDF/TSV recordings into the shipped derived artefacts is outside this package's one-command reproduction boundary.
- **Submission DOI:** to be added after the software and data records are deposited.

## Repository citation

See `CITATION.cff`. This is a companion analysis repository for one paper, not the broader SurgIntent programme repository.

## Figures

Regenerate the current data-driven figures with `python scripts/p5_make_figures.py --data-dir /path/to/P5_derived_data_v1.0.1/Reproducibility --output-dir figure_output`. This writes main Figures 1–3, Supplementary Figures S2–S4, and the graphical abstract. Supplementary Figure S1 is a static reproducibility-boundary diagram supplied with the submission package.
