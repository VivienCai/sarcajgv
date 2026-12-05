import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


RUNNER = Path(__file__).resolve().parents[1] / "notebooks" / "svm_experiments.py"


def sample(comment, label):
    return comment, label, hashlib.sha256(comment.casefold().encode("utf-8")).hexdigest()


class ValidationSmokeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)
        self.output = self.data_dir / "metrics.json"
        self.write_split("train", [
            sample("literal one", 0),
            sample("literal two", 0),
            sample("sarcasm three", 1),
            sample("sarcasm four", 1),
        ])
        self.validation = [
            sample("literal exclusive one", 0),
            sample("sarcasm exclusive two", 1),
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
        result = self.run_cli("--development")
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = json.loads(self.output.read_text())
        self.assertEqual(metrics["dataset_verification"], "unverified_development")
        self.assertTrue(metrics["classifier"]["converged"])
        self.assertEqual(metrics["tfidf"]["features"], 2)
        self.assertEqual(metrics["tfidf"]["training_nonzero"], 4)
        self.assertEqual(metrics["validation"]["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(metrics["validation"]["f1"], 1.0)

    def write_reference(self, *, include_labels=True):
        result = self.run_cli("--development")
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = json.loads(self.output.read_text())
        reference = self.data_dir / "reference.json"
        keys = ["sample_ids_sha256"]
        if include_labels:
            keys.append("sample_id_labels_sha256")
        reference.write_text(json.dumps({"splits": {
            name: {key: metrics[section][key] for key in keys}
            for name, section in (("train", "training"), ("validation", "validation"))
        }}))
        return reference

    def test_reference_rejects_label_swap(self):
        reference = self.write_reference()
        self.write_split("validation", [
            (comment, 1 - label, sample_id) for comment, label, sample_id in self.validation
        ])
        result = self.run_cli("--reference", str(reference))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("validation: sample_id_labels_sha256 does not match", result.stderr)

    def test_reference_requires_label_fingerprint(self):
        reference = self.write_reference(include_labels=False)
        result = self.run_cli("--reference", str(reference))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing sample_id_labels_sha256", result.stderr)

    def test_reference_rejects_modified_comment(self):
        reference = self.write_reference()
        comment, label, sample_id = self.validation[0]
        self.write_split("validation", [(comment + " edited", label, sample_id), self.validation[1]])
        result = self.run_cli("--reference", str(reference))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sample_id does not match comment", result.stderr)

    def test_reference_requires_official_split_counts(self):
        reference = self.write_reference()
        result = self.run_cli("--reference", str(reference))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("train: official split requires 35,000 examples per class", result.stderr)

    def test_tuning_exports_train_only_predictions(self):
        with patch.object(sys, "path", [str(RUNNER.parent), *sys.path]):
            import svm_experiments
            import svm_tuning

        test_rows = [sample("literal held out", 0), sample("sarcasm held out", 1)]
        self.write_split("test", test_rows)
        counts = {"train": 4, "validation": 2, "test": 2}
        reference = {
            name: svm_experiments.read_split(self.data_dir / f"{name}.csv").summary()
            for name in counts
        }
        predictions = self.data_dir / "predictions"
        with patch.dict(svm_experiments.EXPECTED_ROWS, counts):
            metrics = svm_tuning.run(self.data_dir, reference, predictions, "fixture CPU")

        self.assertEqual(metrics["selected_c"], min(svm_tuning.C_VALUES))
        self.assertEqual(metrics["training"]["rows"], 4)
        self.assertEqual(metrics["training"]["accuracy"], 1.0)
        self.assertEqual(metrics["test"]["f1"], 1.0)
        self.assertEqual(metrics["supplementary_train_validation_refit"]["training_rows"], 6)
        self.assertEqual(len(metrics["validation_trials"]), len(svm_tuning.C_VALUES))
        for name, rows in (("validation", self.validation), ("test", test_rows)):
            with (predictions / f"{name}.csv").open(newline="") as source:
                exported = list(csv.DictReader(source))
            self.assertEqual([row["sample_id"] for row in exported], [row[2] for row in rows])
            for actual, (_, label, _) in zip(exported, rows):
                self.assertEqual(int(actual["label"]), label)
                self.assertEqual(int(actual["prediction"]), label)
                self.assertEqual(int(float(actual["decision_score"]) > 0), label)


if __name__ == "__main__":
    unittest.main()
