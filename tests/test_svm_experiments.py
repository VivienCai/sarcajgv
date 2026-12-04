import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


RUNNER = Path(__file__).resolve().parents[1] / "notebooks" / "svm_experiments.py"


class ValidationSmokeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)
        self.output = self.data_dir / "metrics.json"
        self.write_split("train", [
            ("literal one", 0, "a"),
            ("literal two", 0, "b"),
            ("sarcasm three", 1, "c"),
            ("sarcasm four", 1, "d"),
        ])
        self.validation = [
            ("literal exclusive one", 0, "e"),
            ("sarcasm exclusive two", 1, "f"),
        ]
        self.write_split("validation", self.validation)

    def write_split(self, split, rows):
        with (self.data_dir / f"{split}.csv").open("w", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(("comment", "label", "sample_id"))
            writer.writerows(rows)

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(RUNNER), "--data-dir", str(self.data_dir),
             "--output", str(self.output), *args],
            capture_output=True, text=True,
        )

    def test_training_and_export_without_test_csv(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = json.loads(self.output.read_text())
        self.assertTrue(metrics["classifier"]["converged"])
        self.assertEqual(metrics["tfidf"]["features"], 2)
        self.assertEqual(metrics["tfidf"]["training_nonzero"], 4)
        self.assertEqual(metrics["validation"]["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(metrics["validation"]["f1"], 1.0)

    def test_reference_rejects_label_swap(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = json.loads(self.output.read_text())
        reference = self.data_dir / "reference.json"
        reference.write_text(json.dumps({"splits": {
            "train": metrics["training"], "validation": metrics["validation"],
        }}))
        self.write_split("validation", [
            (comment, 1 - label, sample_id) for comment, label, sample_id in self.validation
        ])
        result = self.run_cli("--reference", str(reference))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("validation: sample_id_labels_sha256 does not match", result.stderr)


if __name__ == "__main__":
    unittest.main()
