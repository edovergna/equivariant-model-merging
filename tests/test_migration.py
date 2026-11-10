"""Artifact checksums, safe extraction and immutable historical paths."""
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from common import runtime
from scripts import migrate_workspace as migration


class MigrationTests(unittest.TestCase):
    def test_roundtrip_checksums_exclusions_and_relocated_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);source=base/'source';source.mkdir()
            for name in ('results/stable','results/active','.deps/ZipIt','.deps/spherical-mnist-env'):
                (source/name).mkdir(parents=True)
            original=source/'results/stable/state.bin';original.write_bytes(bytes(range(256))*50)
            os.link(original,source/'results/stable/shared.bin')
            (source/'results/stable/protocol.json').write_text(json.dumps(dict(checkpoint=str(original))))
            (source/'results/active/incomplete.json').write_text('{}')
            (source/'.deps/ZipIt/model.py').write_text('model=1\n')
            (source/'.deps/spherical-mnist-env/rebuildable.bin').write_bytes(b'old environment')
            def bundle(arguments,**kwargs):Path(arguments[3]).write_bytes(b'git-bundle-fixture')
            with patch.object(migration,'ROOT',source),patch.object(migration.subprocess,'run',side_effect=bundle):
                migration.pack(base/'download','artifacts-base',['results','.deps'],['results/active'])
            metadata=json.loads((base/'download/artifacts-base.manifest.json').read_text())
            names={r['path'] for r in metadata['files']}
            self.assertIn('.deps/ZipIt/model.py',names)
            self.assertNotIn('results/active/incomplete.json',names)
            self.assertNotIn('.deps/spherical-mnist-env/rebuildable.bin',names)
            self.assertFalse((base/'download/READY.json').exists())
            with patch.object(migration,'ROOT',source),patch.object(migration.subprocess,'run',side_effect=bundle), patch.object(migration.subprocess,'check_output',return_value='fixture-revision'):
                migration.pack(base/'download','artifacts-ablation',['results/active'],[])
            ready=json.loads((base/'download/READY.json').read_text())
            self.assertTrue(ready['ready_for_download'])
            self.assertEqual(ready['files']['artifacts-base.tar.gz']['sha256'],migration.digest(base/'download/artifacts-base.tar.gz'))
            destination=base/'restored'
            migration.restore(base/'download/artifacts-base.tar.gz',base/'download/artifacts-base.manifest.json',destination)
            restored=destination/'results/stable/state.bin'
            self.assertEqual(restored.read_bytes(),original.read_bytes())
            protocol=json.loads((destination/'results/stable/protocol.json').read_text())
            self.assertEqual(protocol['checkpoint'],str(original))
            with patch.object(runtime,'__file__',str(destination/'common/runtime.py')):
                self.assertEqual(runtime.artifact_path(protocol['checkpoint']).resolve(),restored.resolve())
            (base/'download/artifacts-base.tar.gz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'):
                migration.restore(base/'download/artifacts-base.tar.gz',base/'download/artifacts-base.manifest.json',destination)

    def test_restore_rejects_path_traversal_even_with_a_valid_archive_checksum(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);archive=root/'unsafe.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                member=tarfile.TarInfo('../outside');member.size=4;tar.addfile(member,io.BytesIO(b'evil'))
            metadata=root/'manifest.json'
            metadata.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=[])))
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                migration.restore(archive,metadata,root/'restore')
            self.assertFalse((root/'outside').exists())


if __name__=='__main__':unittest.main()
