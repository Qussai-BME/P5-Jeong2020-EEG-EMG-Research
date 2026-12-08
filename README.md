<div align="center">

# P5 — EEG–EMG Fusion for Eleven-Class Motor Imagery on Jeong2020

**A strict cross-subject evaluation of four fixed LDA pipelines with auditable cached-input reproduction**

[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/qussai-bme/p5-jeong2020-eeg-emg-research?utm_source=readme&utm_medium=badge)

</div>


## Part of the Human Motor Intelligence (HMI) Research Programme

This research repository is part of the **Human Motor Intelligence (HMI)** programme, a coordinated research initiative focused on **Cross-Subject Biosignal Decoding, Generalization, and Reliable Intent-to-Action Systems**.

HMI brings together six independent research studies (P1–P6), organized into three complementary research tracks:

| Research Track | Focus | Studies |
|---|---|---|
| **Track I — sEMG-Based Motor Decoding** | Surface electromyography (sEMG), motor representation, and cross-subject decoding | P1–P3 |
| **Track II — EEG and Multimodal Biosignal Decoding** | EEG-based decoding, multimodal biosignal analysis, and generalization across subjects | P4–P5 |
| **Track III — Reliable Intent-to-Action Systems** | Reliability-oriented approaches connecting decoded intent with dependable action-level systems | P6 |

### Programme Resources

- **Programme Repository:** [Human Motor Intelligence — HMI](https://github.com/Qussai-BME/Human-Motor-Intelligence-Programme-)
- **Programme DOI:** [10.5281/zenodo.24850757](https://doi.org/10.5281/zenodo.24850757)
- **Programme Scope:** Cross-subject biosignal decoding, generalization, research reproducibility, and reliable intent-to-action systems.

### Research Structure and Independence

HMI provides a unified programme-level structure for research organization, study indexing, evidence governance, and cross-study scientific context. However, **P1–P6 remain independent research studies**, each retaining its own repository, methodology, datasets and data provenance, experimental protocols, implementation, results, publications, and study-specific persistent identifiers.

Programme membership does not imply shared datasets, merged implementations, identical experimental protocols, or interchangeable results. Each study's scientific claims and reproducibility boundaries are defined by its own documented evidence.

For the programme-wide research structure, study registry, and documentation, visit the [official HMI repository](https://github.com/Qussai-BME/Human-Motor-Intelligence-Programme-).
P5 evaluates four fixed EEG, EMG, and fusion pipelines for **eleven-class upper-limb motor imagery** using the public Jeong2020 dataset. The evaluation uses strict leave-one-subject-out (LOSO) validation: no data from the held-out participant are used for scaling, classifier fitting, feature selection, calibration, or model selection. The analysis is deliberately narrow and transparent: handcrafted signal features, shrinkage LDA, participant-level inference, chance-referenced interpretation, multiplicity correction, and release of the feature caches and predictions needed to reproduce the declared modelling stage.

The study asks whether simple, fixed EEG–EMG fusion rules improve cross-subject decoding over EEG-only or EMG-only baselines in this particular eleven-class motor-imagery setting. Its conclusions are restricted to the tested representations, classifiers, dataset, and offline protocol; they are not a general verdict on multimodal fusion.

> **Reproducibility boundary:** the public release reruns the StandardScaler/LDA modelling stage from 24 verified derived-feature caches. It does **not** rerun feature extraction from the raw BDF/TSV recordings.

## Release records

| Record | Version | Persistent identifier |
|---|---:|---|
| Analysis software and reproduction tools | `v1.0.1` | [10.5281/zenodo.24834683](https://doi.org/10.5281/zenodo.24834683) |
| Derived feature caches, predictions, and statistical outputs | `v1.0.1` | [10.5281/zenodo.24835533](https://doi.org/10.5281/zenodo.24835533) |
| Upstream Jeong2020 NEMAR derivative | `v1.0.2` | [10.82901/nemar.nm000311](https://doi.org/10.82901/nemar.nm000311) |
| Original Jeong2020 dataset article | 2020 | [10.1093/gigascience/giaa098](https://doi.org/10.1093/gigascience/giaa098) |

The software and derived-data records are separate deposits. The software DOI identifies the code release; the derived-data DOI identifies the caches, provenance, predictions, and statistics. The NEMAR DOI and the original article DOI identify the upstream data resource and its publication.

## Study at a glance

| Component | P5 design |
|---|---|
| Signal modalities | EEG and EMG |
| Source | Jeong2020, NEMAR derivative `nm000311`, version `v1.0.2` |
| Source cohort | 25 participants in the source resource |
| Analysed cohort | 24 participants (`sub-1`–`sub-22`, `sub-24`, `sub-25`) |
| Task | Eleven-class upper-limb motor imagery |
| Evaluation | 24-fold leave-one-subject-out (LOSO) |
| Trials | 550 retained trials per participant; 13,200 total |
| Fixed pipelines | EEG-only LDA, EMG-only LDA, early-fusion LDA, late-fusion LDA |
| Primary endpoint | Macro-F1 |
| Secondary analyses | Accuracy and balanced accuracy |
| Main inference unit | Participant |

The eleven motor-imagery classes are six reaching directions, three grasp types, and two wrist-twisting movements. The analysis uses motor imagery, not movement-execution trials.

## Dataset and feature representation

The source Jeong2020 resource includes synchronised EEG, EMG, EOG, motor-imagery, and movement-execution recordings. P5 analyses motor-imagery data only. The analysed cohort comprises 24 participants, all three motor-imagery runs, all eleven labels, and 550 retained trials per participant. Participant `sub-23` is not included because the required motor-imagery acquisition was unavailable in the source files used for this analysis.

The feature representation is fixed and handcrafted:

### EEG features — 120 dimensions

For each of 60 retained EEG channels, log-power summaries are computed in two frequency bands:

- 8–12 Hz;
- 13–30 Hz.

### EMG features — 21 dimensions

For each of seven retained EMG channels, the following time-domain features are computed:

- mean absolute value (MAV);
- root mean square (RMS);
- waveform length (WL).

The four EOG channels are excluded. Features are computed over a four-second window beginning at the event onset at the source sampling rate of 1,000 Hz. Source event sample indices were checked against event onsets for the retained records. The derived cache and provenance files record the feature arrays and their source receipts; the raw BDF and event TSV recordings are not included in the public archive.

## Fixed pipelines and leakage control

Four pipelines are evaluated:

1. **EEG-only LDA:** StandardScaler followed by shrinkage LDA using the 120 EEG features.
2. **EMG-only LDA:** StandardScaler followed by shrinkage LDA using the 21 EMG features.
3. **Early-fusion LDA:** concatenate EEG and EMG features, then apply StandardScaler and shrinkage LDA.
4. **Late-fusion LDA:** train separate EEG-only and EMG-only LDA pipelines and average their predicted class probabilities arithmetically.

In every LOSO fold, scalers and classifiers are fitted on the 23 training participants only. The held-out participant is not used for fitting, scaling, feature selection, calibration, model selection, or adaptation. No hyperparameter search, target-side adaptation, deep fusion, or missing-modality experiment forms part of the primary analysis.

## Main findings

Macro-F1 is the primary endpoint. All four fixed pipelines had mean macro-F1 below the stratified-dummy reference (0.0905) in this eleven-class setting.

| Condition | Mean macro-F1 | Subject-level SD |
|---|---:|---:|
| EEG-only LDA | 0.081270 | 0.025176 |
| EMG-only LDA | 0.048437 | 0.025741 |
| Early-fusion LDA | 0.075407 | 0.034111 |
| Late-fusion LDA | 0.080516 | 0.031544 |
| Stratified-dummy reference | 0.090465 | 0.000670 |
| Majority-class floor | 0.015152 | 0.000000 |

The Friedman test across the four pipelines was significant (`χ²(3) = 16.25`, `p = 0.0010`). This omnibus result is driven by the low EMG-only condition; it does not establish that fusion is superior. Neither early nor late fusion improved on EEG-only after Holm correction (`pHolm = 1.0` for both primary pairwise contrasts). The available comparisons with the stratified-dummy reference did not establish a statistically significant difference for EEG-only or late fusion after Holm correction (`pHolm = 0.118`); the dummy mean was nevertheless descriptively higher than every pipeline mean.

In post hoc accuracy analyses, EEG-containing pipelines reached approximately 11.3–11.4% compared with the uniform-chance level of 9.09% (Holm-adjusted `p = 0.0062`), while EMG-only accuracy was 9.54% (`p = 0.241`). These accuracy analyses are secondary/post hoc and do not replace the primary macro-F1 endpoint.

The study does **not** conclude that EMG contains no useful information or that EEG–EMG fusion is generally ineffective. It shows that these fixed handcrafted features and LDA fusion rules did not demonstrate an improvement over EEG-only under this particular offline, eleven-class, participant-held-out protocol.

## Reproducibility

### What is included

The companion derived-data archive contains:

- 24 participant feature caches (`.npz`), each paired with a provenance JSON file;
- 144 source receipts recorded in the provenance files (72 BDF source files and 72 event TSV files, including file names, source references, sizes, and SHA-256 hashes);
- 13,200 trial-level records, one per retained trial, with predictions for all four pipelines;
- participant-level and final statistical outputs in CSV/JSON formats;
- a source/event alignment audit summary, reproducibility-scope note, file index, and SHA-256 manifest.

### What can be reproduced

Starting from the 24 feature caches, the software reruns the four LOSO modelling pipelines (StandardScaler and shrinkage LDA), regenerates the 13,200 trial-level records for each condition, and re-derives participant-level metrics and the reported statistical analyses, including Friedman and paired Wilcoxon tests, Holm correction, effect sizes, and bootstrap confidence intervals. The regenerated predictions are checked against the released predictions.

### What is outside the release boundary

The archive does not contain raw BDF recordings or event TSV files. It therefore does not rerun source-data download or raw-to-feature extraction. Provenance files identify the source inputs and record their hashes and feature-generation context, but they do not substitute for the raw recordings.

The public reproduction boundary begins at the 24 derived-feature caches: **cache-to-model-to-prediction-to-statistics is reproducible; raw-recording-to-feature extraction is not re-executed by this release.**

## Quick start

### 1. Environment

The software release was tested with Python 3.12. Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Download the companion derived-data archive

Download [P5 derived data v1.0.1](https://doi.org/10.5281/zenodo.24835533) and extract it. The expected input directory is the archive's `Reproducibility/` folder, which contains the prediction files and `cache/` subdirectory.

### 3. Re-run the cached-input modelling and statistical analysis

From the root of this software repository:

```bash
python reproduce_p5.py \
  --data-dir /path/to/P5_derived_data_v1.0.1/Reproducibility \
  --output-dir reproduction_output
```

The script writes `P5_REPRODUCTION_REPORT.json` and returns a non-zero exit status if a check fails.

### 4. Verify the software release

```bash
python verify_release.py
```

To verify the derived-data archive independently, run `python verify_data.py` from the extracted data-archive root.

## Regenerate figures

```bash
python scripts/p5_make_figures.py \
  --data-dir /path/to/P5_derived_data_v1.0.1/Reproducibility \
  --output-dir figure_output
```

This generates main Figures 1–3, Supplementary Figures S2–S4, and the graphical abstract. Supplementary Figure S1 is a static reproducibility-boundary diagram supplied with the submission package.

## Repository map

```text
.
├── reproduce_p5.py                 # Cached-input LOSO modelling and statistical reproduction
├── scripts/
│   ├── p5_chance_reference.py       # Chance-referenced and post hoc summaries
│   └── p5_make_figures.py           # Regenerate data-driven figures
├── requirements.txt                # Pinned Python dependencies
├── verify_release.py               # Verify the software release files
├── SHA256SUMS.csv                  # Software-file integrity manifest
├── CITATION.cff                    # Machine-readable software citation
├── LICENSE                         # Apache-2.0 (repository code)
└── DATA_TERMS.md                   # Separate derived-data terms
```

## Citation and provenance

Please cite the software, derived-data archive, and upstream source separately when using the corresponding components:

- **P5 software:** [https://doi.org/10.5281/zenodo.24834683](https://doi.org/10.5281/zenodo.24834683)
- **P5 derived data:** [https://doi.org/10.5281/zenodo.24835533](https://doi.org/10.5281/zenodo.24835533)
- **Upstream NEMAR dataset derivative:** [https://doi.org/10.82901/nemar.nm000311](https://doi.org/10.82901/nemar.nm000311)
- **Original Jeong2020 dataset article:** Jeong et al., *GigaScience* (2020), [https://doi.org/10.1093/gigascience/giaa098](https://doi.org/10.1093/gigascience/giaa098)

The current NEMAR record identifies the upstream derivative as `nm000311`, version `v1.0.2`, with a `CC0-1.0` license. See the [NEMAR data-use policy](https://docs.nemar.org/policies/data-use/) for the conditions governing reuse and sharing of source and derived data.

## Licensing

- **This GitHub repository (original source code and repository documentation): Apache-2.0.** See [`LICENSE`](LICENSE).
- **P5 derived-data archive:** CC0-1.0, aligned with the upstream Jeong2020/NEMAR derivative record.
- **Upstream dataset:** governed by its own NEMAR record and source citation. No raw BDF or event TSV recordings are redistributed in this repository or the companion data archive.

The Apache-2.0 license in this repository applies to the original repository code and documentation. It does not replace the CC0-1.0 terms attached to the derived-data archive or change the terms of the upstream source.

## Scope and limitations

P5 is an offline, single-source evaluation of four fixed LDA pipelines using the stated handcrafted features and eleven motor-imagery classes. It is not a test of every EEG–EMG fusion strategy, a clinical or prosthetic-control validation, a real-time deployment, or evidence that EMG is generally uninformative. Interpret the findings within the analysed 24 participants, the specified Jeong2020 derivative, fixed feature definitions, LDA pipelines, and strict LOSO protocol.

## Maintainer

**Qussai Adlbi**  
ORCID: [0009-0000-7667-1992](https://orcid.org/0009-0000-7667-1992)
