"""Prepared residual sources: topology, symmetry, checkpoint and trainer gates."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset
from escnn import nn as enn

from experiments.mnist.disjoint_tasks import train_endpoints
from experiments.mnist.residual import (build_residual_model, check_model, factory_for, load_config,
    CIFAR_CLASSES, CLIP_COMMIT, evaluate_prototype_source)
from experiments.mnist.run import checkpoint_sha256
from common.runtime import save_checkpoint
from experiments.mnist.data import image_dataset, training_data
from experiments.mnist.run import validate_config
from common.engine import classification_optimizer, epoch_learning_rate


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self):
        return load_config(Path("configs/mnist/stage2_residual_mnist_c4.json"))

    def prototype_config(self,root):
        config=load_config(Path('configs/cifar10/stage3_residual_c4.json'))
        config['architecture']['fields']=[1,2,4]
        vectors=torch.nn.functional.normalize(torch.randn(10,512),dim=-1)
        path=root/'prototypes.pt'
        torch.save(dict(vectors=vectors,class_names=list(CIFAR_CLASSES),model_name='ViT-B/32',clip_commit=CLIP_COMMIT),path)
        config['architecture']['readout']=dict(kind='clip_text',dimension=512,prototype_bank=str(path),
            prototype_sha256=checkpoint_sha256(path),logit_scale=100.)
        return config,vectors

    def test_clip_readout_target_order_invariance_gradient_and_reload(self):
        from experiments.mnist.residual_merging import TensorResidual
        torch.manual_seed(445)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config,vectors=self.prototype_config(root)
            a,_=factory_for(config,'a')('eq',1.,'C4')
            b,metadata=factory_for(config,'b')('eq',1.,'C4')
            b.load_state_dict(dict(a.state_dict(),task_indices=torch.arange(5,10)),strict=True)
            a.eval();b.eval();images=torch.randn(4,3,33,33)
            with torch.no_grad():
                expected=100*torch.nn.functional.normalize(a.encode_images(images),dim=-1)@vectors.T
                torch.testing.assert_close(a(images),expected[:,:5])
                torch.testing.assert_close(b(images),expected[:,5:])
                for turn in range(4):
                    torch.testing.assert_close(b.all_class_logits(torch.rot90(images,turn,(-2,-1))),expected,
                                               atol=3e-5,rtol=3e-4)
            self.assertFalse(a.class_vectors.requires_grad)
            self.assertEqual(metadata['embedding_dimension'],512)
            self.assertEqual(metadata['task_classes'],[5,6,7,8,9])
            loss=torch.nn.functional.cross_entropy(b(images),torch.arange(4))
            loss.backward()
            self.assertTrue(torch.isfinite(b.head.weight.grad).all())
            self.assertGreater(float(b.head.weight.grad.norm()),0.)
            torch.testing.assert_close(b.class_vectors,vectors,atol=0,rtol=0)
            save_checkpoint(root/'source.pt',b,{})
            restored,_=factory_for(config,'b')('eq',1.,'C4')
            restored.load_state_dict(torch.load(root/'source.pt',weights_only=True)['state_dict'],strict=True)
            restored.eval()
            with torch.no_grad():torch.testing.assert_close(restored(images),b(images))
            exported=TensorResidual(b).eval()
            with torch.no_grad():
                torch.testing.assert_close(exported(images),b(images),atol=3e-5,rtol=3e-4)
                torch.testing.assert_close(exported.encode_images(images),b.encode_images(images),atol=3e-5,rtol=3e-4)
                torch.testing.assert_close(exported.all_class_logits(images),b.all_class_logits(images),atol=3e-5,rtol=3e-4)
            config['architecture']['readout']['prototype_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'checksum'):
                factory_for(config,'a')('eq',1.,'C4')

    def test_clip_endpoint_training_and_all_class_source_evaluation(self):
        from torch.utils.data import DataLoader
        torch.manual_seed(446)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config,vectors=self.prototype_config(root)
            config['training'].update(epochs=1,seeds=[0],num_workers=0,threads=2,batch_size=5)
            data=TensorDataset(torch.randn(10,3,33,33),torch.arange(10)%5)
            tasks={t:data for t in ('a','b')}
            with patch('experiments.mnist.disjoint_tasks.task_datasets',return_value=(tasks,tasks,{})):
                train_endpoints(config['training'],root,root/'sources',torch.device('cpu'),'eq','b',[0],
                                model_factory=factory_for(config,'b'))
            path=root/'sources/endpoints/eq/task_b/seed_0/best.pt'
            saved=torch.load(path,weights_only=True)
            self.assertEqual(saved['model_seed'],10000)
            self.assertEqual(saved['state_dict']['task_indices'].tolist(),[5,6,7,8,9])
            torch.testing.assert_close(saved['state_dict']['class_vectors'],vectors,atol=0,rtol=0)
            model,_=factory_for(config,'b')('eq',1.,'C4')
            model.load_state_dict(saved['state_dict'],strict=True)
            global_data=TensorDataset(torch.randn(20,3,33,33),torch.arange(20)%10)
            metrics,predictions=evaluate_prototype_source(model,DataLoader(global_data,batch_size=5),torch.device('cpu'))
            scores,labels=predictions['logits'],predictions['labels']
            self.assertEqual(tuple(scores.shape),(20,4,10))
            self.assertEqual(metrics['supported_classes'],list(range(10)))
            self.assertAlmostEqual(metrics['joint_accuracy'],
                (scores.argmax(-1)==labels[:,None]).double().mean().item())
            for i,t in enumerate(('a','b')):
                selected=labels//5==i
                expected=(scores[selected,:,5*i:5*(i+1)].argmax(-1)==(labels[selected]%5)[:,None]).double().mean().item()
                self.assertEqual(metrics[f'task_{t}_accuracy'],expected)
            self.assertLess(metrics['mean_invariance_error'],1e-8)

    def test_cifar_configuration_optimizer_schedule_and_rgb_symmetry(self):
        config = load_config(Path("configs/cifar10/stage3_residual_c4.json"))
        config["architecture"]["fields"] = [1, 2, 4]
        model, metadata = factory_for(config)("eq", 1., "C4")
        self.assertEqual((metadata["input_channels"], metadata["input_size"]), (3, 33))
        optimizer = classification_optimizer(model, config["training"])
        self.assertIsInstance(optimizer, torch.optim.SGD)
        for epoch, expected in ((1, .1), (60, .1), (61, .02), (121, .004), (181, .0008)):
            self.assertAlmostEqual(epoch_learning_rate(optimizer, config["training"], epoch), expected)
        data = TensorDataset(torch.randn(4, 3, 33, 33), torch.arange(4))
        with tempfile.TemporaryDirectory() as directory, patch(
                "experiments.mnist.residual.task_datasets",
                return_value=({t: data for t in ("a", "b")}, {t: data for t in ("a", "b")}, {})):
            output = Path(directory) / "check"
            check_model(config, output, Path(directory), torch.device("cpu"))
            result = json.loads((output / "checks.json").read_text())
            self.assertTrue(result["passed"])
            self.assertEqual([b["shape"][-1] for b in result["blocks"]], [33, 33, 17, 17, 9, 9])
        invalid = copy.deepcopy(config["training"])
        invalid["validation_size"] = 50000
        with self.assertRaises(ValueError):
            validate_config(invalid)

    def test_cifar_targets_split_and_calibration_are_deterministic(self):
        import numpy as np
        from PIL import Image
        class FakeCIFAR:
            def __init__(self, root, train, transform, download):
                self.targets, self.transform = list(range(10)) * 6, transform
            def __len__(self):
                return len(self.targets)
            def __getitem__(self, index):
                value = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3) % 256
                return self.transform(Image.fromarray(value.astype(np.uint8))), self.targets[index]
        training = load_config(Path("configs/cifar10/stage3_residual_c4.json"))["training"]
        training.update(validation_size=10, train_limit=None, validation_limit=None)
        with patch("experiments.mnist.data.CIFAR10", FakeCIFAR):
            train, val, split = training_data(Path("unused"), training, augment=True)
            calibration, plain_val, plain_split = training_data(Path("unused"), training)
            self.assertEqual(split, plain_split)
            self.assertFalse(set(split["train"]) & set(split["validation"]))
            self.assertIsInstance(calibration.dataset.targets, torch.Tensor)
            self.assertIsNot(train.dataset, val.dataset)
            self.assertEqual(calibration[0][0].shape, (3, 33, 33))
            torch.testing.assert_close(calibration[0][0], calibration[0][0], atol=0, rtol=0)
            torch.testing.assert_close(val[0][0], plain_val[0][0], atol=0, rtol=0)
            from experiments.mnist.data import transform
            image = Image.fromarray((np.arange(32*32*3).reshape(32,32,3)%256).astype(np.uint8))
            preprocessing = transform("cifar10")
            reference = preprocessing(image)
            for turn in range(4):
                rotated = Image.fromarray(np.rot90(np.asarray(image),turn).copy())
                torch.testing.assert_close(preprocessing(rotated), torch.rot90(reference,turn,(-2,-1)),
                                           atol=2e-6, rtol=2e-6)
            self.assertNotIn("RandomCrop", repr(calibration.dataset.transform))
            self.assertIn("RandomCrop", repr(train.dataset.transform))

    def test_datasets_change_only_dataset_identity(self):
        a = self.config()
        b = load_config(Path("configs/mnist/stage2_residual_fashion_mnist_c4.json"))
        self.assertEqual(a["training"]["dataset"], "mnist")
        self.assertEqual(b["training"]["dataset"], "fashion_mnist")
        b["training"]["dataset"] = "mnist"
        self.assertEqual(a, b)
        model, metadata = build_residual_model(a["architecture"])
        self.assertEqual((metadata["identity_shortcuts"], metadata["projection_shortcuts"]), (4, 2))
        self.assertEqual(metadata["scalar_widths"], [24, 48, 96])
        self.assertTrue(
            all(
                rep == model.gspace.regular_repr
                for block in model.blocks
                for rep in block.out_type.representations
            )
        )
        groups = {}
        for spec in model.interface_plan():
            if spec["stream_map"] is not None:
                groups.setdefault(spec["stream_map"], []).append(spec["name"])
        self.assertEqual(
            groups,
            dict(
                stage1=["stem", "block1/output", "block2/output"],
                stage2=["block3/output", "block4/output"],
                stage3=["block5/output", "block6/output"],
            ),
        )

    def test_zero_residual_branch_exposes_correct_identity_or_projection(self):
        config = self.config()
        config["architecture"]["fields"] = [1, 2, 4]
        model, _ = build_residual_model(config["architecture"])
        for index in (0, 2):
            block = model.blocks[index]
            with torch.no_grad():
                block.conv2.weights.zero_()
            block.eval()
            images = enn.GeometricTensor(torch.randn(2, block.in_type.size, 29, 29), block.in_type)
            with torch.no_grad():
                expected = (
                    images
                    if block.shortcut is None
                    else block.shortcut(block.relu1(block.bn1(images)))
                )
                torch.testing.assert_close(block(images).tensor, expected.tensor, atol=0, rtol=0)

    def test_architecture_check_covers_symmetry_gradient_reload_and_input_data(self):
        config = self.config()
        config["architecture"]["fields"] = [1, 2, 4]
        data = TensorDataset(torch.randn(4, 1, 29, 29), torch.tensor([0, 1, 2, 3]))
        tasks = {t: data for t in ("a", "b")}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "experiments.mnist.residual.task_datasets",
                return_value=(tasks, tasks, dict(train=[0, 1], validation=[2, 3])),
            ),
        ):
            output = Path(directory) / "checks"
            check_model(config, output, Path(directory), torch.device("cpu"))
            result = json.loads((output / "checks.json").read_text())
            self.assertTrue(result["passed"])
            self.assertTrue(result["strict_reload_passed"])
            self.assertFalse(result["source_training_performed"])
            self.assertEqual([r["shape"][-1] for r in result["blocks"]], [29, 29, 15, 15, 8, 8])

    def test_existing_source_trainer_uses_residual_factory(self):
        config = self.config()
        config["architecture"]["fields"] = [1, 2, 4]
        config["training"].update(epochs=1, seeds=[0], num_workers=0, threads=2, batch_size=2)
        data = TensorDataset(torch.randn(4, 1, 29, 29), torch.tensor([0, 1, 2, 3]))
        tasks = {t: data for t in ("a", "b")}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "experiments.mnist.disjoint_tasks.task_datasets",
                return_value=(tasks, tasks, dict(train=[0, 1], validation=[2, 3])),
            ),
        ):
            root = Path(directory)
            train_endpoints(
                config["training"],
                root,
                root / "sources",
                torch.device("cpu"),
                "eq",
                "a",
                [0],
                model_factory=factory_for(config),
            )
            p = root / "sources/endpoints/eq/task_a/seed_0/best.pt"
            saved = torch.load(p, map_location="cpu", weights_only=True)
            self.assertIn("residual", saved["architecture"]["name"])
            model, architecture = factory_for(config)("eq", 1.0, "C4")
            self.assertEqual(architecture, saved["architecture"])
            model.load_state_dict(saved["state_dict"], strict=True)
            self.assertTrue((p.parent / "complete.json").exists())


if __name__ == "__main__":
    unittest.main()
