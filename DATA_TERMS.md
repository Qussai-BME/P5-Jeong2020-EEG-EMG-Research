# P5 data terms and provenance

The code and original repository documentation in this GitHub project are licensed under Apache-2.0 (see `LICENSE`). That license applies to the repository software; it does not replace the terms attached to the separately deposited derived-data archive or the upstream dataset.

## Companion derived-data archive

The P5 derived-data archive (v1.0.1; DOI: https://doi.org/10.5281/zenodo.24835533) contains 24 derived-feature caches and matching provenance files, trial-level predictions, participant-level/statistical outputs, and source-alignment records. It does not redistribute raw BDF recordings or event TSV files. The archive is released under CC0-1.0.

## Upstream source

The analysis uses the Jeong2020 NEMAR derivative `nm000311`, version `v1.0.2` (DOI: https://doi.org/10.82901/nemar.nm000311), whose current record lists CC0-1.0. The derived-data release follows that source-record designation. The original source article is Jeong et al. (2020), *GigaScience*, https://doi.org/10.1093/gigascience/giaa098.

NEMAR's [data-use policy](https://docs.nemar.org/policies/data-use/) states that the source dataset license governs sharing of the dataset and material derived from it. Users should consult the upstream record and current policy before reusing or redistributing source data or derivatives.

The public P5 reproduction boundary begins with the released feature caches. The modelling stage and statistical analysis can be rerun from those caches; raw BDF/TSV-to-feature extraction is not re-executed by the public release. See `P5_REPRODUCIBILITY_SCOPE.md` in the companion data archive.
