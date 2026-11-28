"""Unit tests for PALEO-SC preprocessing, input validation, routing, and adapter checks."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from paleosc_preprocessing import (
    FIFTEEN_COLUMNS,
    NINE_COLUMNS,
    MeasuredCompositionPreprocessor,
    close,
    detect_route_and_extract,
    indices,
)
from tabfm_adapter import normalise

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTEXTS_DIR = REPO_ROOT / "reference_contexts"


class TestPreprocessingAndValidation(unittest.TestCase):
    def test_close_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            close(np.array([[-0.1, 0.5, 0.6]]))
        with self.assertRaises(ValueError):
            close(np.array([[0.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            close(np.array([[np.nan, 0.5, 0.5]]))

    def test_preprocessor_rejects_negative_and_all_zero_rows(self) -> None:
        prep = MeasuredCompositionPreprocessor.from_json(
            CONTEXTS_DIR / "repeat_1_nine_components_preprocessing.json"
        )
        neg = np.full((1, 9), 0.1)
        neg[0, 0] = -0.01
        with self.assertRaises(ValueError):
            prep.replace(neg)

        all_zero = np.zeros((1, 9))
        with self.assertRaises(ValueError):
            prep.replace(all_zero)

    def test_scale_invariance_for_peak_areas_and_percentages(self) -> None:
        prep = MeasuredCompositionPreprocessor.from_json(
            CONTEXTS_DIR / "repeat_1_fifteen_components_preprocessing.json"
        )
        x_frac = np.array(
            [[0.45, 0.05, 0.0, 0.15, 0.03, 0.0, 0.04, 0.0, 0.0, 0.15, 0.02, 0.0, 0.09, 0.02, 0.0]]
        )
        f_frac = prep.transform_array(x_frac)
        f_pct = prep.transform_array(x_frac * 100.0)
        f_area = prep.transform_array(x_frac * 1e6)
        self.assertLess(np.max(np.abs(f_frac - f_pct)), 1e-6)
        self.assertLess(np.max(np.abs(f_frac - f_area)), 1e-6)

    def test_incomplete_15_component_table_raises_error(self) -> None:
        df15 = pd.read_csv(REPO_ROOT / "examples" / "example_15_components.csv")
        incomplete = df15.drop(columns=["IIIc'"])
        with self.assertRaises(ValueError):
            detect_route_and_extract(incomplete, route="auto")

    def test_short_15_component_table_cannot_force_route_nine(self) -> None:
        df15 = pd.read_csv(REPO_ROOT / "examples" / "example_15_components.csv")
        with self.assertRaises(ValueError):
            detect_route_and_extract(df15, route="nine")

    def test_derived_indices_match_saved_npz(self) -> None:
        with np.load(
            CONTEXTS_DIR / "repeat_1_fifteen_components.npz", allow_pickle=False
        ) as z:
            x_train = z["x_train"].astype(float)
        recomputed = indices(x_train[:, :15])
        max_diff = np.max(np.abs(recomputed - x_train[:, 15:]))
        self.assertLess(max_diff, 1e-5)

    def test_auto_route_detection_on_examples(self) -> None:
        df15 = pd.read_csv(REPO_ROOT / "examples" / "example_15_components.csv")
        route15, ext15 = detect_route_and_extract(df15, route="auto")
        self.assertEqual(route15, "fifteen")
        self.assertEqual(list(ext15.columns), FIFTEEN_COLUMNS)

        df9 = pd.read_csv(REPO_ROOT / "examples" / "example_9_components.csv")
        route9, ext9 = detect_route_and_extract(df9, route="auto")
        self.assertEqual(route9, "nine")
        self.assertEqual(list(ext9.columns), NINE_COLUMNS)

    def test_normalise_rejects_negative_and_all_zero_probabilities(self) -> None:
        with self.assertRaises(ValueError):
            normalise(np.array([[-0.1, 0.5, 0.3, 0.3]]))
        with self.assertRaises(ValueError):
            normalise(np.array([[0.0, 0.0, 0.0, 0.0]]))
        valid = normalise(np.array([[0.1, 0.2, 0.6, 0.1]]))
        self.assertTrue(np.allclose(valid.sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
