"""Keep historical checkpoint paths usable after retiring transfer packaging."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import runtime


class ArtifactPathTests(unittest.TestCase):
    def test_relocated_checkpoint_resolves_without_rewriting_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'results/source/best.pt'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'checkpoint')
            original = '/old/workspace/results/source/best.pt'
            mapping = root / '.migration-roots.json'
            mapping.write_text(json.dumps({'original_roots': ['/old/workspace']}))
            with patch.object(runtime, '__file__', str(root / 'common/runtime.py')):
                self.assertEqual(runtime.artifact_path(original).resolve(), checkpoint.resolve())
                self.assertEqual(runtime.artifact_path('results/source/best.pt'), Path('results/source/best.pt'))
                missing = '/old/workspace/results/missing.pt'
                self.assertEqual(runtime.artifact_path(missing), Path(missing))
                unrelated = '/another/workspace/results/source/best.pt'
                self.assertEqual(runtime.artifact_path(unrelated), Path(unrelated))
            self.assertEqual(json.loads(mapping.read_text())['original_roots'], ['/old/workspace'])


if __name__ == '__main__':
    unittest.main()
