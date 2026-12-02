"""Ordinary ResNet specialists: identity evaluation, native CIFAR augmentation."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from common.engine import classification_optimizer, epoch_learning_rate, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, write_json
from experiments.planar.data import stratified_indices
from experiments.planar.disjoint_tasks import RemappedTaskDataset, TASKS, evaluate_task
from experiments.planar.ordinary_resnet import build_model


def loaders(config, task, seed):
    p, c = config['preprocessing'], config['training']
    base = [transforms.ToTensor(), transforms.Normalize(p['mean'], p['std'])]
    train = datasets.CIFAR10('data', train=True, download=False, transform=transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] + base))
    val = datasets.CIFAR10('data', train=True, download=False, transform=transforms.Compose(base))
    train.targets = torch.tensor(train.targets)
    val.targets = torch.tensor(val.targets)
    validation = stratified_indices(val.targets, c['validation_size'], c['split_seed'])
    mask = torch.ones(len(val), dtype=torch.bool)
    mask[validation] = False
    ids = mask.nonzero().flatten().tolist()
    split = dict(train=ids, validation=validation.tolist())
    assert not set(ids) & set(split['validation'])
    a = RemappedTaskDataset(Subset(train, ids), TASKS[task])
    b = RemappedTaskDataset(Subset(val, split['validation']), TASKS[task])
    assert len(a) == 22500 and len(b) == 2500
    kwargs = dict(batch_size=c['batch_size'], num_workers=4, pin_memory=True)
    return (DataLoader(a, shuffle=True, generator=torch.Generator().manual_seed(seed+1), **kwargs),
            DataLoader(b, shuffle=False, **kwargs), split)


def run(launch, stage, index):
    config_path = launch/'config.json'
    config = json.loads(config_path.read_text())
    checks = json.loads((launch/'preflight/checks.json').read_text())
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert checks['passed'] and checks['config_sha256'] == digest
    if stage == 'train':
        gate = json.loads((launch/'timing/complete.json').read_text())
        assert gate['passed'] and gate['config_sha256'] == digest
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    indices = [0, 1] if stage == 'time' else [index]
    timing = []
    for i in indices:
        assert 0 <= i < 10
        pair, task = i//2, ('a' if i%2 == 0 else 'b')
        seed = pair + (10000 if task == 'b' else 0)
        seed_everything(seed)
        output = launch/('timing' if stage == 'time' else 'sources')/f'pair_{pair}'/task
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        train, val, split = loaders(config, task, seed)
        write_json(output/'split_indices.json', split)
        model = build_model(config).cuda()
        optimizer = classification_optimizer(model, config['training'])
        metadata = dict(config=config, config_sha256=digest, task=task, replicate=pair,
                        model_seed=seed, environment=environment_info('cuda'), test_evaluated=False)
        write_json(output/'protocol.json', metadata)
        history, best = [], float('inf')
        epochs = 1 if stage == 'time' else config['training']['epochs']
        for epoch in range(1, epochs+1):
            start = time.monotonic()
            rate = epoch_learning_rate(optimizer, config['training'], epoch)
            metrics = train_epoch(model, train, optimizer, 'cuda', lambda x, g: x, None)
            validation = evaluate_task(model, val, 'cuda', [('identity', lambda x: x)])
            history.append(dict(epoch=epoch, train=metrics, validation=validation, learning_rate=rate))
            save_checkpoint(output/'last.pt', model, dict(**metadata, epoch=epoch, validation=validation))
            if validation['cross_entropy'] < best:
                best = validation['cross_entropy']
                save_checkpoint(output/'best.pt', model, dict(**metadata, epoch=epoch, validation=validation))
            torch.cuda.synchronize()
            history[-1]['seconds'] = time.monotonic()-start
            write_json(output/'history.json', history)
            print(f'{stage} pair={pair} task={task} epoch={epoch} {validation}', flush=True)
        restored = build_model(config).cuda().eval()
        restored.load_state_dict(torch.load(output/'best.pt', map_location='cpu', weights_only=True)['state_dict'], strict=True)
        repeated = evaluate_task(restored, val, 'cuda', [('identity', lambda x: x)])
        assert abs(repeated['cross_entropy']-best) < 1e-6
        write_json(output/'complete.json', dict(passed=True, epochs=epochs, best_validation_ce=best,
            strict_reload_passed=True, test_evaluated=False))
        timing.append(dict(task=task, epoch_seconds=history[0]['seconds'],
                           buffered_run_hours=history[0]['seconds']*config['training']['epochs']*1.5/3600))
        del model, restored, optimizer
    if stage == 'time':
        write_json(launch/'timing/timing.json', timing)
        assert all(row['buffered_run_hours'] < 4 for row in timing), 'Four-hour training budget exceeded'
        write_json(launch/'timing/complete.json', dict(passed=True, config_sha256=digest, rows=timing))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['time', 'train'])
    parser.add_argument('--launch', type=Path, required=True)
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    run(args.launch, args.stage, args.index)
