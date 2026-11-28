"""Preprocessing and derived index calculation for PALEO-SC.

Supports both conventional 9-component and isomer-resolved 15-component
brGDGT relative abundance datasets. Preprocessing parameters (zero-replacement
thresholds and index medians) are fitted strictly on reference samples and
reused for evaluation or new-sample inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FIFTEEN_COLUMNS = [
    "br_Ia",
    "br_Ib",
    "br_Ic",
    "br_IIa_5Me",
    "br_IIb_5Me",
    "br_IIc_5Me",
    "br_IIIa_5Me",
    "br_IIIb_5Me",
    "br_IIIc_5Me",
    "br_IIa_6Me",
    "br_IIb_6Me",
    "br_IIc_6Me",
    "br_IIIa_6Me",
    "br_IIIb_6Me",
    "br_IIIc_6Me",
]

NINE_COLUMNS = [
    "native9_br_Ia",
    "native9_br_Ib",
    "native9_br_Ic",
    "native9_br_IIa_total",
    "native9_br_IIb_total",
    "native9_br_IIc_total",
    "native9_br_IIIa_total",
    "native9_br_IIIb_total",
    "native9_br_IIIc_total",
]

SHORT_FIFTEEN_COLUMNS = [
    "Ia",
    "Ib",
    "Ic",
    "IIa",
    "IIb",
    "IIc",
    "IIIa",
    "IIIb",
    "IIIc",
    "IIa'",
    "IIb'",
    "IIc'",
    "IIIa'",
    "IIIb'",
    "IIIc'",
]

SHORT_NINE_COLUMNS = [
    "Ia",
    "Ib",
    "Ic",
    "IIa",
    "IIb",
    "IIc",
    "IIIa",
    "IIIb",
    "IIIc",
]

SIX_METHYL_CANONICAL = FIFTEEN_COLUMNS[9:]
SIX_METHYL_SHORT = SHORT_FIFTEEN_COLUMNS[9:]

DESCRIPTORS = [
    "MBT5Me",
    "MBT6Me",
    "CBTprime",
    "IR6Me",
    "DC",
    "frac_tetra",
    "frac_penta",
    "frac_hexa",
    "frac_6Me",
]


def _normalize_prime(name: str) -> str:
    """Standardize Unicode prime characters to ASCII apostrophe."""
    return name.strip().replace("\u2032", "'").replace("\u2019", "'")


def detect_route_and_extract(
    frame: pd.DataFrame,
    route: str = "auto",
) -> tuple[str, pd.DataFrame]:
    """Detect 15- or 9-component brGDGT configuration and return canonical columns.

    Accepts either canonical column names (``br_Ia`` ... ``br_IIIc_6Me`` or
    ``native9_br_Ia`` ... ``native9_br_IIIc_total``) or standard publication
    compound names (``Ia`` ... ``IIIc'`` for 15-component data; ``Ia`` ... ``IIIc``
    for conventional co-eluting 9-component data).

    Routing rules:
    * If any 6-methyl isomer column is present but the 15-component set is
      incomplete, a ``ValueError`` is raised rather than falling back to the
      9-component branch.
    * Short-form 15-component tables (where ``IIa`` represents 5-methyl IIa
      only) cannot be truncated to ``--route nine``; explicit ``native9_br_*``
      columns are required when a paired table contains both configurations.
    * If both complete canonical 15- and 9-component sets are present,
      ``route="auto"`` prioritizes the isomer-resolved ``"fifteen"`` branch.
    """
    col_map = {_normalize_prime(col): col for col in frame.columns}

    has_canonical_15 = all(col in frame.columns for col in FIFTEEN_COLUMNS)
    has_short_15 = all(col in col_map for col in SHORT_FIFTEEN_COLUMNS)
    has_canonical_9 = all(col in frame.columns for col in NINE_COLUMNS)
    has_short_9 = all(col in col_map for col in SHORT_NINE_COLUMNS)

    has_any_canonical_6me = any(col in frame.columns for col in SIX_METHYL_CANONICAL)
    has_any_short_6me = any(col in col_map for col in SIX_METHYL_SHORT)

    if has_any_canonical_6me and not has_canonical_15:
        missing = [col for col in FIFTEEN_COLUMNS if col not in frame.columns]
        raise ValueError(
            "Incomplete 15-component brGDGT table: partial 6-methyl columns were "
            f"detected, but the following columns are missing: {missing}. "
            "Do not route isomer-separated data to the conventional 9-component branch."
        )
    if has_any_short_6me and not has_short_15:
        missing = [col for col in SHORT_FIFTEEN_COLUMNS if col not in col_map]
        raise ValueError(
            "Incomplete 15-component brGDGT table: partial 6-methyl columns were "
            f"detected, but the following columns are missing: {missing}. "
            "Do not route isomer-separated data to the conventional 9-component branch."
        )

    if route == "auto":
        if has_canonical_15 or has_short_15:
            selected_route = "fifteen"
        elif has_canonical_9 or has_short_9:
            selected_route = "nine"
        else:
            raise ValueError(
                "Could not detect a valid 15- or 9-component brGDGT column set. "
                f"Expected either {SHORT_FIFTEEN_COLUMNS} (or canonical {FIFTEEN_COLUMNS}) "
                f"for 15-component data, or {SHORT_NINE_COLUMNS} (or canonical {NINE_COLUMNS}) "
                "for 9-component data."
            )
    elif route in ("fifteen", "nine"):
        selected_route = route
    else:
        raise ValueError(f"Unsupported route '{route}'. Expected 'auto', 'fifteen', or 'nine'.")

    if selected_route == "fifteen":
        if has_canonical_15:
            extracted = frame[FIFTEEN_COLUMNS].copy()
        elif has_short_15:
            extracted = pd.DataFrame(
                {
                    canonical: frame[col_map[short]].to_numpy(dtype=float)
                    for canonical, short in zip(FIFTEEN_COLUMNS, SHORT_FIFTEEN_COLUMNS)
                },
                index=frame.index,
            )
        else:
            raise ValueError(
                "Requested route 'fifteen', but required 15-component columns are missing."
            )
    else:
        if has_canonical_9:
            extracted = frame[NINE_COLUMNS].copy()
        elif has_short_9:
            if has_short_15 or has_any_short_6me:
                raise ValueError(
                    "Cannot apply route 'nine' to a short-form 15-component table because "
                    "5-methyl compounds (e.g., IIa) are not equivalent to co-eluting "
                    "9-component peaks (IIa + IIa'). Use route 'fifteen' or provide "
                    "explicit co-eluting columns (native9_br_*)."
                )
            extracted = pd.DataFrame(
                {
                    canonical: frame[col_map[short]].to_numpy(dtype=float)
                    for canonical, short in zip(NINE_COLUMNS, SHORT_NINE_COLUMNS)
                },
                index=frame.index,
            )
        else:
            raise ValueError(
                "Requested route 'nine', but required 9-component columns are missing."
            )

    return selected_route, extracted


def close(x: np.ndarray) -> np.ndarray:
    """Normalize each row of brGDGT abundances to sum to 1."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D composition array, got shape {arr.shape}.")
    total = arr.sum(axis=1, keepdims=True)
    if not np.isfinite(arr).all() or (arr < 0).any() or (total <= 0).any():
        raise ValueError("Composition must be finite, non-negative, and have positive row sums.")
    return arr / total


def indices(x: np.ndarray) -> np.ndarray:
    """Compute the nine derived geochemical indices from 15-component abundances."""
    (
        Ia,
        Ib,
        Ic,
        IIa,
        IIb,
        IIc,
        IIIa,
        IIIb,
        IIIc,
        IIap,
        IIbp,
        IIcp,
        IIIap,
        IIIbp,
        IIIcp,
    ) = x.T
    tiny = np.finfo(float).tiny

    mbt5 = (Ia + Ib + Ic) / np.maximum(Ia + Ib + Ic + IIa + IIb + IIc + IIIa, tiny)
    mbt6 = (Ia + Ib + Ic) / np.maximum(Ia + Ib + Ic + IIap + IIbp + IIcp + IIIap, tiny)
    cbt = np.log10(
        np.maximum(Ic + IIap + IIbp + IIcp + IIIap + IIIbp + IIIcp, tiny)
        / np.maximum(Ia + IIa + IIIa, tiny)
    )
    ir6 = (IIap + IIbp + IIcp + IIIap + IIIbp + IIIcp) / np.maximum(
        IIa + IIb + IIc + IIIa + IIIb + IIIc + IIap + IIbp + IIcp + IIIap + IIIbp + IIIcp,
        tiny,
    )
    dc = (Ib + 2.0 * Ic + IIb + IIbp) / np.maximum(
        Ia + Ib + Ic + IIa + IIap + IIb + IIbp, tiny
    )
    frac_tetra = Ia + Ib + Ic
    frac_penta = IIa + IIb + IIc + IIap + IIbp + IIcp
    frac_hexa = IIIa + IIIb + IIIc + IIIap + IIIbp + IIIcp
    frac_6me = IIap + IIbp + IIcp + IIIap + IIIbp + IIIcp

    return np.column_stack(
        [mbt5, mbt6, cbt, ir6, dc, frac_tetra, frac_penta, frac_hexa, frac_6me]
    )


class MeasuredCompositionPreprocessor:
    """Preprocessor for conventional 9-component and isomer-resolved 15-component brGDGTs."""

    def __init__(self, route: str) -> None:
        if route not in ("nine", "fifteen"):
            raise ValueError(f"Unsupported route '{route}'. Expected 'nine' or 'fifteen'.")
        self.route = route
        self.columns = NINE_COLUMNS if route == "nine" else FIFTEEN_COLUMNS
        self.replacement: np.ndarray | None = None
        self.index_median: np.ndarray | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "MeasuredCompositionPreprocessor":
        """Load fitted preprocessing parameters from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        preprocessor = cls(payload["route"])
        if list(payload["columns"]) != preprocessor.columns:
            raise ValueError(
                f"Column mismatch in {path}: expected {preprocessor.columns}, "
                f"got {payload['columns']}."
            )
        preprocessor.replacement = np.asarray(payload["replacement"], dtype=float)
        if preprocessor.replacement.shape != (len(preprocessor.columns),):
            raise ValueError(f"Invalid replacement vector length in {path}.")
        if preprocessor.route == "fifteen":
            if payload.get("index_median") is None:
                raise ValueError(f"Missing 'index_median' for 15-component preprocessor in {path}.")
            preprocessor.index_median = np.asarray(payload["index_median"], dtype=float)
            if preprocessor.index_median.shape != (len(DESCRIPTORS),):
                raise ValueError(f"Invalid 'index_median' length in {path}.")
        else:
            preprocessor.index_median = None
        return preprocessor

    def fit(self, frame: pd.DataFrame) -> "MeasuredCompositionPreprocessor":
        """Fit zero-replacement thresholds and index medians on reference samples."""
        x = close(frame[self.columns].to_numpy(dtype=float))
        self.replacement = np.asarray(
            [max(col[col > 0].min() * 0.5, 1e-9) if (col > 0).any() else 1e-9 for col in x.T],
            dtype=float,
        )
        if self.route == "fifteen":
            derived = indices(self.replace(x))
            derived[~np.isfinite(derived)] = np.nan
            medians = np.nanmedian(derived, axis=0)
            self.index_median = np.where(np.isfinite(medians), medians, 0.0)
        return self

    def replace(self, x: np.ndarray) -> np.ndarray:
        """Validate, normalize to relative abundances, replace exact zeros, and renormalize."""
        if self.replacement is None:
            raise ValueError("Preprocessor must be fitted or loaded via from_json() before use.")
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(self.columns):
            raise ValueError(
                f"Expected a 2D array with {len(self.columns)} columns for route '{self.route}', "
                f"got shape {arr.shape}."
            )
        # Normalize first so raw peak areas, percentages, and fractional abundances are equivalent.
        closed_input = close(arr)
        replaced = np.where(closed_input == 0.0, self.replacement, closed_input)
        return close(replaced)

    def transform_array(self, x: np.ndarray) -> np.ndarray:
        """Transform a 2D array of abundances into model input features."""
        closed = self.replace(x)
        if self.route == "nine":
            return closed.astype(np.float32)
        if self.index_median is None:
            raise ValueError("Missing fitted index medians for 15-component transformation.")
        derived = indices(closed)
        derived = np.where(np.isfinite(derived), derived, self.index_median)
        return np.column_stack([closed, derived]).astype(np.float32)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame containing canonical brGDGT columns."""
        return self.transform_array(frame[self.columns].to_numpy(dtype=float))

    def training_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        """Apply compositional closure before feature transformation for reference matrices."""
        return self.transform_array(self.replace(frame[self.columns].to_numpy(dtype=float)))
