"""Validate reference contexts and reproduce PALEO-SC holdout test predictions.

By default, this script validates all six packaged reference/evaluation contexts
(3 random splits x 2 component branches) without downloading model weights or
running GPU inference. Pass ``--run-inference`` to execute TabFM v1.0.0 inference
and internal multiclass vector calibration.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["Soil", "Peat", "Lake", "Marine"]


def validate_contexts(contexts_dir: Path) -> list[dict]:
    """Validate manifest, array shapes, finite values, label sets, and zero leakage."""
    manifest_path = contexts_dir / "context_manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing manifest file: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(manifest) != 6:
        raise ValueError(f"Expected 6 context entries in {manifest_path}, found {len(manifest)}.")

    repeat_splits: dict[str, dict[str, set[str]]] = {}

    for row in manifest:
        npz_path = contexts_dir / row["path"]
        if not npz_path.exists():
            raise ValueError(f"Missing context archive: {npz_path}")

        prep_name = row["path"].replace(".npz", "_preprocessing.json")
        prep_path = contexts_dir / prep_name
        if not prep_path.exists():
            raise ValueError(f"Missing preprocessing metadata: {prep_path}")
        prep_meta = json.loads(prep_path.read_text(encoding="utf-8"))
        if prep_meta.get("route") != row["route"]:
            raise ValueError(
                f"Route mismatch between manifest ({row['route']}) and {prep_path} "
                f"({prep_meta.get('route')})."
            )

        with np.load(npz_path, allow_pickle=False) as z:
            x_train = z["x_train"]
            y_train = z["y_train"].astype(str)
            x_eval = z["x_eval"]
            y_eval = z["y_eval"].astype(str)
            train_ids = z["train_ids"].astype(str)
            eval_ids = z["eval_ids"].astype(str)
            fit_seed = int(z["fit_seed"])

        if x_train.shape != (row["development_n"], row["features"]):
            raise ValueError(
                f"{npz_path.name}: expected x_train shape "
                f"{(row['development_n'], row['features'])}, got {x_train.shape}."
            )
        if x_eval.shape != (row["evaluation_n"], row["features"]):
            raise ValueError(
                f"{npz_path.name}: expected x_eval shape "
                f"{(row['evaluation_n'], row['features'])}, got {x_eval.shape}."
            )
        if len(y_train) != len(x_train) or len(train_ids) != len(x_train):
            raise ValueError(f"{npz_path.name}: train labels/IDs do not match x_train rows.")
        if len(y_eval) != len(x_eval) or len(eval_ids) != len(x_eval):
            raise ValueError(f"{npz_path.name}: eval labels/IDs do not match x_eval rows.")
        if not np.isfinite(x_train).all() or not np.isfinite(x_eval).all():
            raise ValueError(f"{npz_path.name}: feature matrix contains NaN or infinite values.")
        if len(set(train_ids)) != len(train_ids) or len(set(eval_ids)) != len(eval_ids):
            raise ValueError(f"{npz_path.name}: duplicate sample IDs detected within split.")
        if not set(train_ids).isdisjoint(set(eval_ids)):
            raise ValueError(f"{npz_path.name}: train and evaluation sample IDs overlap.")
        if set(y_train) != set(CLASSES):
            raise ValueError(f"{npz_path.name}: unexpected class labels in y_train: {set(y_train)}.")
        if fit_seed != int(row["fit_seed"]):
            raise ValueError(
                f"{npz_path.name}: fit_seed ({fit_seed}) does not match manifest ({row['fit_seed']})."
            )

        repeat_key = row["repeat"]
        repeat_splits.setdefault(repeat_key, {"train": set(), "eval": set()})
        repeat_splits[repeat_key]["train"].update(train_ids)
        repeat_splits[repeat_key]["eval"].update(eval_ids)

    for repeat_key, id_sets in repeat_splits.items():
        if not id_sets["train"].isdisjoint(id_sets["eval"]):
            raise ValueError(
                f"Cross-branch data leakage detected in {repeat_key}: "
                "paired sample IDs appear in both training and evaluation sets."
            )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate PALEO-SC reference contexts and optionally reproduce holdout test predictions."
    )
    parser.add_argument(
        "--contexts",
        type=Path,
        default=Path(__file__).parent / "reference_contexts",
        help="Directory containing context_manifest.json and .npz/.json context files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "reproduced_predictions",
        help="Output directory for reproduced holdout probabilities and calibration parameters.",
    )
    parser.add_argument(
        "--run-inference",
        action="store_true",
        help="Run full TabFM v1.0.0 inference and vector calibration.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Computation device for TabFM inference (default: cuda).",
    )
    args = parser.parse_args()

    manifest = validate_contexts(args.contexts)
    print(
        "Validated all six reference contexts (shapes, finite values, class labels, "
        "and zero intra- and cross-branch sample-ID overlap). No model inference has run.",
        flush=True,
    )
    if not args.run_inference:
        return

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Output directory '{args.output}' is not empty; specify a new directory "
            "so previous results are not overwritten."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["FOUNDATION_DEVICE"] = args.device

    from tabfm_adapter import load_model, predict

    model = load_model(device=args.device)
    frames = []
    params = []

    for row in manifest:
        with np.load(args.contexts / row["path"], allow_pickle=False) as z:
            x_train = z["x_train"]
            y_train = z["y_train"].astype(str)
            x_eval = z["x_eval"]
            y_eval = z["y_eval"].astype(str)
            eval_ids = z["eval_ids"].astype(str)
            fit_seed = int(z["fit_seed"])

        prob, meta = predict(
            model=model,
            x_train=x_train,
            y_train=y_train,
            x_eval=x_eval,
            seed=fit_seed,
            calibration="vector",
            device=args.device,
        )
        frame = pd.DataFrame(prob, columns=[f"prob_{label.lower()}" for label in CLASSES])
        frame.insert(0, "sample_id", eval_ids)
        frame.insert(0, "route", row["route"])
        frame.insert(0, "repeat", row["repeat"])
        frame["truth"] = y_eval
        frame["predicted"] = np.asarray(CLASSES)[prob.argmax(axis=1)]
        frames.append(frame)
        params.append(
            {
                "repeat": row["repeat"],
                "route": row["route"],
                "calibration": meta,
            }
        )
        print(f"Completed {row['repeat']} ({row['route']})", flush=True)

    out_df = pd.concat(frames, ignore_index=True)
    out_df.to_csv(args.output / "holdout_probabilities.csv", index=False)
    (args.output / "calibration_parameters.json").write_text(
        json.dumps(params, indent=2), encoding="utf-8"
    )
    print(
        "Inference completed. Note that CPU execution uses float32 instead of CUDA "
        "bfloat16 and may differ slightly in floating-point precision.",
        flush=True,
    )


if __name__ == "__main__":
    main()
