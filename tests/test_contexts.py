"""Unit tests for packaged reference contexts and CLI dry-run validation."""

import subprocess
import sys
import unittest
from pathlib import Path

from reproduce_holdout import validate_contexts

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTEXTS_DIR = REPO_ROOT / "reference_contexts"


class TestContextsAndCLI(unittest.TestCase):
    def test_validate_all_six_contexts(self) -> None:
        manifest = validate_contexts(CONTEXTS_DIR)
        self.assertEqual(len(manifest), 6)

    def test_predict_cli_validate_only_examples(self) -> None:
        for example_name in ("example_15_components.csv", "example_9_components.csv"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "predict.py"),
                    "--input",
                    str(REPO_ROOT / "examples" / example_name),
                    "--validate-only",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Validation-only mode enabled", proc.stdout)


if __name__ == "__main__":
    unittest.main()
