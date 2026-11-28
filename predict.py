"""Predict environmental source probabilities for new brGDGT CSV datasets with PALEO-SC.

Automatically detects whether the input CSV provides isomer-resolved 15-component
or conventional 9-component brGDGT relative abundances, loads the corresponding
fitted preprocessing parameters and reference contexts across all three splits,
and outputs mean calibrated probabilities, min-max probability ranges across
the three repeats, predicted environmental class, and normalized predictive entropy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from paleosc_preprocessing import MeasuredCompositionPreprocessor, detect_route_and_extract
from reproduce_holdout import CLASSES, validate_contexts


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Compute normalized predictive entropy H = -sum(p ln p) / ln(4) in [0, 1]."""
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1) / np.log(len(CLASSES))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict calibrated brGDGT environmental source probabilities for new samples."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input CSV file containing 15- or 9-component brGDGT relative abundances.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paleosc_predictions.csv"),
        help="Output CSV path for predicted probabilities and entropy.",
    )
    parser.add_argument(
        "--route",
        choices=["auto", "fifteen", "nine"],
        default="auto",
        help="Component branch selection (default: auto-detect from CSV columns).",
    )
    parser.add_argument(
        "--contexts",
        type=Path,
        default=Path(__file__).parent / "reference_contexts",
        help="Directory containing packaged reference contexts and preprocessing JSONs.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Computation device for TabFM inference (default: cuda).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate input CSV, route detection, and preprocessing without loading TabFM.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    input_df = pd.read_csv(args.input)
    if input_df.empty:
        raise ValueError(f"Input CSV is empty: {args.input}")

    route, canonical_df = detect_route_and_extract(input_df, route=args.route)
    manifest = validate_contexts(args.contexts)
    branch_entries = [row for row in manifest if row["route"] == route]
    if len(branch_entries) != 3:
        raise ValueError(f"Expected 3 repeat contexts for route '{route}', found {len(branch_entries)}.")

    transformed_by_repeat = []
    for row in branch_entries:
        prep_path = args.contexts / row["path"].replace(".npz", "_preprocessing.json")
        preprocessor = MeasuredCompositionPreprocessor.from_json(prep_path)
        x_query = preprocessor.transform(canonical_df)
        transformed_by_repeat.append((row, x_query))

    print(
        f"Validated {len(input_df)} sample(s) using the '{route}' branch "
        f"({transformed_by_repeat[0][1].shape[1]} features).",
        flush=True,
    )
    if args.validate_only:
        print("Validation-only mode enabled. No model inference has run.", flush=True)
        return

    os.environ["FOUNDATION_DEVICE"] = args.device
    from tabfm_adapter import load_model, predict

    model = load_model(device=args.device)
    repeat_probs = []

    for row, x_query in transformed_by_repeat:
        with np.load(args.contexts / row["path"], allow_pickle=False) as z:
            x_train = z["x_train"]
            y_train = z["y_train"].astype(str)
            fit_seed = int(z["fit_seed"])

        prob, _ = predict(
            model=model,
            x_train=x_train,
            y_train=y_train,
            x_eval=x_query,
            seed=fit_seed,
            calibration="vector",
            device=args.device,
        )
        repeat_probs.append(prob)
        print(f"Completed {row['repeat']} ({route})", flush=True)

    stacked = np.stack(repeat_probs, axis=0)  # (3, n_samples, 4)
    mean_prob = stacked.mean(axis=0)
    min_prob = stacked.min(axis=0)
    max_prob = stacked.max(axis=0)
    entropy = normalized_entropy(mean_prob)
    predicted_class = np.asarray(CLASSES)[mean_prob.argmax(axis=1)]

    result_df = pd.DataFrame(index=input_df.index)
    if "sample_id" in input_df.columns:
        result_df["sample_id"] = input_df["sample_id"]
    else:
        result_df["sample_id"] = [f"sample_{i + 1}" for i in range(len(input_df))]
    result_df["route"] = route
    result_df["predicted_class"] = predicted_class
    result_df["normalized_entropy"] = entropy

    for idx, label in enumerate(CLASSES):
        key = label.lower()
        result_df[f"prob_{key}_mean"] = mean_prob[:, idx]
        result_df[f"prob_{key}_min"] = min_prob[:, idx]
        result_df[f"prob_{key}_max"] = max_prob[:, idx]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(args.output, index=False)
    print(f"Saved predictions for {len(result_df)} sample(s) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
