#!/usr/bin/env python3
"""Exercise the patched upstream trainer on synthetic molecular graphs (no download)."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / '.deps/PlatonicTransformers'
sys.path.insert(0, str(UPSTREAM))

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from platonic_transformers.utils.config_loader import load_config

spec = importlib.util.spec_from_file_location('qm9_upstream', UPSTREAM / 'mains/main_qm9_regr.py')
qm9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm9)


def fixture():
    generator = torch.Generator().manual_seed(123)
    graphs = []
    for index in range(20):
        atoms = 3 + index % 4
        x = torch.zeros(atoms, 11)
        x[:, 0] = 1
        graphs.append(Data(x=x, pos=torch.randn(atoms, 3, generator=generator),
                           y=torch.arange(19).float().reshape(1, -1) + index))
    dataset = InMemoryDataset()
    dataset.data, dataset.slices = dataset.collate(graphs)
    return dataset


def main():
    torch.set_num_threads(2)
    config = load_config(ROOT / 'configs/qm9/smoke.yaml')
    config.dataset.num_splits = [12, 4, 4]
    with tempfile.TemporaryDirectory(prefix='qm9-training-check-') as directory:
        config.system.output_dir = directory
        with patch.object(qm9, 'QM9', side_effect=lambda **kwargs: fixture()), \
             patch.object(qm9.QM9Model, 'test_step', side_effect=AssertionError('Test data used')):
            qm9.main(config)
            complete = json.loads(Path(directory, 'complete.json').read_text())
            checkpoint = complete['best_checkpoint']
            model = qm9.QM9Model.load_from_checkpoint(checkpoint, weights_only=False)
            assert model.strict_loading
            assert 'avg_num_nodes' in model.state_dict()
            with np.load(Path(directory, 'split_indices.npz')) as splits:
                expected = np.random.RandomState(42).permutation(20)
                np.testing.assert_array_equal(splits['train'], expected[:12])
                np.testing.assert_array_equal(splits['val'], expected[12:16])
                np.testing.assert_array_equal(splits['test'], expected[16:])
                targets = torch.tensor(expected[:12] + 1, dtype=torch.float32)  # alpha column
                torch.testing.assert_close(model.shift, targets.mean())
                torch.testing.assert_close(model.scale, targets.std(unbiased=False))
            _, validation, _ = qm9.load_data(config)
            batch = next(iter(validation))
            model.eval()
            with torch.no_grad():
                predictions = model(batch)
            assert torch.isfinite(predictions).all()
            reloaded = qm9.QM9Model.load_from_checkpoint(checkpoint, weights_only=False).eval()
            with torch.no_grad():
                torch.testing.assert_close(predictions, reloaded(batch), rtol=0, atol=0)
            try:
                qm9.main(config)
            except FileExistsError:
                pass
            else:
                raise AssertionError('Existing run was overwritten')
            config.testing.resume_ckpt = complete['last_checkpoint']
            qm9.main(config)
    print('PASS: train/validation, fixed splits, training-only statistics, strict reload, '
          'identical predictions, overwrite protection, explicit resume, no test evaluation')


if __name__ == '__main__':
    main()
