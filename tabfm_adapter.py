"""TabFM v1.0.0 inference and multiclass vector calibration adapter for PALEO-SC.

Exposes two probability modes:
* ``none``: native TabFM probabilities without calibration.
* ``vector``: TabFM internal multiclass vector calibration fitted from
  5-fold out-of-fold predictions within the reference modeling set.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

CLASSES = np.asarray(["Soil", "Peat", "Lake", "Marine"], dtype=object)


def normalise(probability: np.ndarray) -> np.ndarray:
    """Validate class probabilities, clip numerical underflow, and normalize rows to sum to 1."""
    arr = np.asarray(probability, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(CLASSES):
        raise ValueError(
            f"Expected a 2D probability array with {len(CLASSES)} columns, got shape {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Predicted probabilities contain NaN or infinite values.")
    if (arr < 0).any():
        raise ValueError("Predicted probabilities contain negative values.")
    if (arr.sum(axis=1) <= 0).any():
        raise ValueError("Predicted probabilities contain an all-zero row.")
    arr = np.clip(arr, 1e-12, None)
    return arr / arr.sum(axis=1, keepdims=True)


def load_model(device: str | None = None):
    """Load the frozen TabFM v1.0.0 classification backbone."""
    import torch
    from tabfm import tabfm_v1_0_0_pytorch

    target_device = device or os.environ.get("FOUNDATION_DEVICE", "cuda")
    return tabfm_v1_0_0_pytorch.load(
        model_type="classification",
        device=target_device,
        dtype=torch.bfloat16 if target_device == "cuda" else torch.float32,
        use_cache=True,
    )


def predict(
    model: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    seed: int,
    calibration: str = "vector",
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run TabFM in-context inference and optional internal multiclass vector calibration."""
    if calibration not in ("none", "vector"):
        raise ValueError(f"Unsupported calibration mode '{calibration}'. Expected 'none' or 'vector'.")

    from tabfm import TabFMClassifier

    class_to_idx = {label: idx for idx, label in enumerate(CLASSES)}
    try:
        encoded = np.asarray([class_to_idx[str(value)] for value in y_train], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Unknown environmental class label in y_train: {exc}") from exc

    target_device = device or os.environ.get("FOUNDATION_DEVICE", "cuda")
    method = None if calibration == "none" else "vector"

    estimator = TabFMClassifier(
        model=model,
        n_estimators=1,
        norm_methods="none",
        feat_shuffle_method="none",
        class_shift=False,
        permute_categorical=False,
        max_num_features=500,
        max_num_rows=None,
        average_logits=True,
        use_amp=(target_device == "cuda"),
        batch_size=1,
        random_state=seed,
        verbose=False,
        binary_calibration_method=None,
        multiclass_calibration_method=method,
        num_folds_for_cv=5,
        n_feature_crosses=0,
        n_svd_features=0,
        enable_nnls=False,
        calibration_lambda=0.01,
        min_rows_for_single_val_split=2000,
    )
    estimator.fit(np.asarray(x_train, dtype=np.float32), encoded)
    raw = estimator.predict_proba(np.asarray(x_eval, dtype=np.float32))

    probability = np.zeros((len(x_eval), len(CLASSES)), dtype=float)
    for col_idx, encoded_class in enumerate(np.asarray(estimator.classes_, dtype=int)):
        probability[:, encoded_class] = raw[:, col_idx]

    active_method = getattr(estimator, "active_calibration_method_", None)
    calibration_params = {
        key: np.asarray(value).tolist()
        for key, value in getattr(estimator, "calibration_params_", {}).items()
    }

    if calibration == "vector":
        if active_method != "vector":
            raise RuntimeError(
                f"Expected active_calibration_method_ == 'vector', but got '{active_method}'."
            )
        if not calibration_params:
            raise RuntimeError("Multiclass vector calibration succeeded without fitted parameters.")

    normalized = normalise(probability)
    if not np.allclose(normalized.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("Normalized class probabilities do not sum to 1.")

    meta = {
        "requested_calibration": calibration,
        "active_calibration_method": active_method,
        "calibration_params": calibration_params,
    }
    return normalized, meta
