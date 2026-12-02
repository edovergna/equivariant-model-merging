"""Native pinned ResNet portability preflight. Run computation through Slurm."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torchvision import datasets, transforms

from common.runtime import environment_info, seed_everything, write_json
from common.zipit_reference import official_graph, audit_resnet_transport
from experiments.planar.residual_merging import transport_conv, transport_norm


def build_model(config):
    namespace, provenance = official_graph()
    architecture = config['architecture']
    assert provenance['revision'] == architecture['revision']
    return namespace['ResNet'](namespace['BasicBlock'], architecture['blocks_per_stage'],
                              w=architecture['width'], num_classes=architecture['classes_per_task'])


def preflight(config_path, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text())
    torch.set_num_threads(4)
    seed_everything(610)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    output.mkdir(parents=True)
    model = build_model(config).cuda().eval()
    preprocessing = config['preprocessing']
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        preprocessing['mean'], preprocessing['std'])])
    data = datasets.CIFAR10('data', train=True, download=False, transform=transform)
    images = torch.stack([data[i][0] for i in range(4)]).cuda()
    assert images.shape == (4, 3, 32, 32)
    assert len(data) == 50000
    with torch.no_grad():
        expected = model(images)
    assert expected.shape == (4, 5) and torch.isfinite(expected).all()
    path = output / 'reload_fixture.pt'
    torch.save(model.state_dict(), path)
    restored = build_model(config).cuda().eval()
    restored.load_state_dict(torch.load(path, weights_only=True, map_location='cuda'), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(images), expected, atol=0, rtol=0)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(model(images), torch.arange(4, device='cuda')).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    audit = audit_resnet_transport(transport_conv, transport_norm)
    write_json(output / 'official_graph_audit.json', audit)
    write_json(output / 'checks.json', dict(passed=True, strict_reload_passed=True,
        finite_gradients=True, native_input_shape=list(images.shape),
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        official_graph_audit_passed=audit['all_passed'],
        graph_audit_scope='existing reduced-width operator audit; x4 fitted adapter still required',
        config=config, config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        environment=environment_info('cuda'), source_training=False, test_evaluated=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    preflight(args.config, args.output_dir)


if __name__ == '__main__':
    main()
