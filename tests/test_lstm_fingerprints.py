import ast
import hashlib
import json
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'validation', 'test')


def fingerprint_functions():
    notebook = json.loads((ROOT / 'notebooks/04_lstm.ipynb').read_text(encoding='utf-8'))
    cell = next(cell for cell in notebook['cells'] if cell['id'] == 'load-data')
    module = ast.parse(''.join(cell['source']))
    names = {'split_fingerprint', 'label_fingerprint', 'verify_against_logistic_regression'}
    module.body = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {'hashlib': hashlib, 'json': json, 'EXPECTED_ROWS': dict.fromkeys(SPLITS)}
    exec(compile(module, '04_lstm.ipynb:load-data', 'exec'), scope)
    return scope


class FingerprintTests(unittest.TestCase):
    def test_opposite_label_swap_fails_official_verification(self):
        functions = fingerprint_functions()
        ids = ['b' * 64, 'a' * 64]
        labels = [1, 0]
        swapped = [0, 1]
        ids_hash = functions['split_fingerprint']
        labels_hash = functions['label_fingerprint']
        self.assertEqual(Counter(labels), Counter(swapped))
        self.assertEqual(ids_hash(ids), ids_hash(ids[::-1]))
        known_digest = hashlib.sha256((('a' * 64) + '\t0\n' + ('b' * 64) + '\t1').encode('utf-8')).hexdigest()
        self.assertEqual(labels_hash(ids, labels), known_digest)
        self.assertEqual(labels_hash(ids[::-1], labels[::-1]), known_digest)
        original = {'sample_ids_sha256': ids_hash(ids), 'sample_id_labels_sha256': known_digest}
        changed = {**original, 'sample_id_labels_sha256': labels_hash(ids, swapped)}
        reference = {split: original for split in SPLITS}
        verify = functions['verify_against_logistic_regression']
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / 'reference.json'
            path.write_text(json.dumps({'splits': reference}), encoding='utf-8')
            self.assertEqual(verify(reference, path, required=True), 'all_three_match')
            with self.assertRaisesRegex(ValueError, r'test\.sample_id_labels_sha256'):
                verify({**reference, 'test': changed}, path, required=True)
            path.write_text(json.dumps({'splits': {split: {'sample_ids_sha256': ids_hash(ids)} for split in SPLITS}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'missing reference'):
                verify(reference, path, required=True)


if __name__ == '__main__':
    unittest.main()
