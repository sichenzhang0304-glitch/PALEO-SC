# PALEO-SC

**PALEO-SC: Probabilistic Source Identification of Isomer-Resolved and Co-Eluting brGDGTs and Its Paleoenvironmental Applications**

PALEO-SC (*Panel-Aware Learning for Environmental Origin from brGDGT Signatures and Compositions*) is a probabilistic machine-learning framework built on the pretrained tabular foundation model **TabFM** (model weights `v1.0.0`, Python package `tabfm==1.0.1`; Kong et al., 2026) for environmental source discrimination of branched glycerol dialkyl glycerol tetraethers (brGDGTs).

Using brGDGT data alone, PALEO-SC automatically routes input samples to either:
- **15-component branch** (24 features: 15 isomer-resolved relative abundances + 9 derived geochemical indices), or
- **9-component branch** (9 conventional co-eluting relative abundances),

and outputs calibrated environmental source probabilities for four classes (**Soil**, **Peat**, **Lake**, and **Marine**) together with normalized predictive entropy.

## Repository Structure

```text
PALEO-SC/
├── README.md                    # Documentation and usage guide
├── LICENSE                      # MIT License (software source code only)
├── DATA_NOTICE.md               # Licensing scope for reference data and TabFM weights
├── CITATION.cff                 # Machine-readable citation metadata
├── requirements.txt             # Tested dependency configuration
├── .gitignore                   # Git ignore rules
├── paleosc_preprocessing.py     # Composition validation, zero replacement, and derived indices
├── tabfm_adapter.py             # TabFM (v1.0.0) inference and multiclass vector calibration
├── predict.py                   # CLI to predict new 15- or 9-component brGDGT CSV datasets
├── reproduce_holdout.py         # Context integrity verification and holdout test reproduction
├── reference_contexts/          # Packaged reference/evaluation splits (3 repeats x 2 branches)
│   ├── context_manifest.json
│   ├── repeat_{1,2,3}_fifteen_components.npz
│   ├── repeat_{1,2,3}_fifteen_components_preprocessing.json
│   ├── repeat_{1,2,3}_nine_components.npz
│   └── repeat_{1,2,3}_nine_components_preprocessing.json
├── examples/                    # Minimal runnable CSV examples
│   ├── example_15_components.csv
│   └── example_9_components.csv
└── tests/                       # Automated unit and integrity tests
    ├── test_preprocessing.py
    └── test_contexts.py
```

## Installation and Tested Environment

Experiments and end-to-end reproduction tests were verified on Windows (64-bit) with an **NVIDIA GeForce RTX 3060 Laptop GPU**, **Python 3.14.2**, **PyTorch 2.11.0+cu128**, **CUDA 12.8** (`bfloat16` mixed precision), and **TabFM 1.0.1** (pretrained weights `v1.0.0`). For CUDA 12.8 GPU environments (matching our tested configuration), install PyTorch with CUDA 12.8 first, followed by the remaining dependencies:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For CPU-only environments, install directly with `pip install -r requirements.txt`.

Key tested packages (`requirements.txt`):
- `numpy==2.5.4`
- `pandas==2.3.3`
- `scikit-learn==1.9.1`
- `torch==2.11.0` (verified with `2.11.0+cu128`)
- `tabfm==1.0.1` (loads frozen pretrained TabFM weights `v1.0.0` automatically on first inference run; internet access is required once to cache the weights locally)

> **Note on model vs. package versions:** The TabFM Python package version is `1.0.1`, while the frozen pretrained classification backbone weights are `v1.0.0`. See Kong et al. (2026; https://doi.org/10.48550/arXiv.2609.37959) for TabFM details.

## Quick Start: Predicting New brGDGT Samples

Prepare a CSV file containing non-negative relative abundances (or peak areas; each row is automatically normalized to sum to 1) with an optional `sample_id` column:

- **15-component CSV columns:** `Ia, Ib, Ic, IIa, IIb, IIc, IIIa, IIIb, IIIc, IIa', IIb', IIc', IIIa', IIIb', IIIc'` (or canonical names `br_Ia ... br_IIIc_6Me`)
- **9-component CSV columns:** `Ia, Ib, Ic, IIa, IIb, IIc, IIIa, IIIb, IIIc` (or canonical names `native9_br_Ia ... native9_br_IIIc_total`)

### 1. Validate your input CSV without running GPU inference

```bash
python predict.py --input examples/example_15_components.csv --validate-only
python predict.py --input examples/example_9_components.csv --validate-only
```

### 2. Run PALEO-SC inference on new samples

```bash
python predict.py --input examples/example_15_components.csv --output paleosc_predictions.csv --device cuda
```

Use `--device cpu` if no CUDA GPU is available (CPU inference runs in `float32` instead of CUDA `bfloat16`, so minor floating-point differences may occur).

The output CSV includes `sample_id`, `route`, `predicted_class`, `normalized_entropy`, and the mean, minimum, and maximum calibrated probabilities (min–max probability ranges across the three repeats) (`prob_{soil,peat,lake,marine}_{mean,min,max}`).

## Reproducing Holdout Test Predictions

### 1. Validate packaged reference contexts (no GPU or weight download required)

```bash
python reproduce_holdout.py --contexts reference_contexts
```

### 2. Reproduce holdout probabilities and fitted calibration parameters

```bash
python reproduce_holdout.py --contexts reference_contexts --output reproduced_predictions --run-inference --device cuda
```

This writes `holdout_probabilities.csv` and `calibration_parameters.json` into the output directory.

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

## License and Third-Party Notices

- **PALEO-SC source code:** Released under the **MIT License** (see `LICENSE`). The MIT License applies **only to the software source code**.
- **Reference brGDGT data (`reference_contexts/`):** Contain processed reference data compiled from previously published studies and are **not covered by the MIT License** (see `DATA_NOTICE.md`). Original sources and attributions are listed in Supplementary Table S6 of the accompanying manuscript.
- **TabFM Python package (`tabfm`):** Licensed under the **Apache-2.0 License**.
- **Pretrained TabFM `v1.0.0` weights:** Governed by the **TabFM Non-Commercial License v1.0** and restricted to non-commercial, non-production research use. The pretrained weights are **not distributed** in this repository and are downloaded separately by the `tabfm` package.

## Citation

If you use PALEO-SC in your research, please cite:

> Zhang, S., Chen, Y., Li, X., 2026. PALEO-SC: Probabilistic Source Identification of Isomer-Resolved and Co-Eluting brGDGTs and Its Paleoenvironmental Applications. *(Manuscript submitted for publication)*
