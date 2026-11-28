# Data Notice and Licensing Scope

The **MIT License** in `LICENSE` applies **only to the PALEO-SC software source code** in this repository (`*.py`, tests, documentation, and configuration files).

## Reference Data (`reference_contexts/`)

Files under `reference_contexts/` contain processed brGDGT feature matrices, environmental class labels (`Soil`, `Peat`, `Lake`, `Marine`), anonymized sample identifiers, and split assignments compiled from previously published studies. These reference data are required for TabFM in-context learning inference and **are not covered by the MIT License**.

Original data sources and full bibliographic attributions for all 8,217 compiled samples are provided in **Supplementary Table S6** of the accompanying manuscript. Users redistributing or reusing the compiled reference data must comply with the licensing and citation terms of the original source publications.

## Pretrained TabFM Weights

Pretrained TabFM (`v1.0.0`) model weights are **not distributed** in this repository. They are downloaded separately at runtime by the `tabfm` Python package (Apache-2.0) and are governed by the **TabFM Non-Commercial License v1.0** (restricted to non-commercial, non-production research use).
