"""Train matched C4 and D4 disjoint specialists on the official PathMNIST splits."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common.engine import classification_optimizer, epoch_learning_rate, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, write_json
from experiments.cifar_campaign import hidden
from experiments.planar.data import augment_d4, resize_cifar_tensor
from experiments.planar.disjoint_tasks import evaluate_task
from experiments.planar.residual import ResidualCNN
from experiments.planar.residual_merging import TensorResidual
from training.planar.runtime import symmetry_actions

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://zenodo.org/records/10519652/files/pathmnist.npz?download=1'
SHA256 = '81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72'
LABELS = ('adipose', 'background', 'debris', 'lymphocytes', 'mucus',
          'smooth muscle', 'normal colon mucosa', 'cancer-associated stroma',
          'colorectal adenocarcinoma epithelium')
JOBS = (('C4', 'a', 0), ('C4', 'b', 1), ('D4', 'a', 0), ('D4', 'b', 1))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def official_split(archive, split):
    sizes = {'train': 89996, 'val': 10004, 'test': 7180}
    images = archive[f'{split}_images']
    labels = archive[f'{split}_labels'].reshape(-1).astype(np.int64)
    if (images.shape != (sizes[split], 28, 28, 3) or images.dtype != np.uint8
            or len(labels) != sizes[split] or set(np.unique(labels)) != set(range(9))):
        raise ValueError(f'Unexpected official {split} arrays')
    return images, labels


def choose_partition(counts):
    total = sum(counts)
    # Minimum train-size imbalance among all four-class subsets. Lexicographic ties.
    left = min(combinations(range(9), 4), key=lambda subset: (abs(total-2*sum(counts[i] for i in subset)), subset))
    return dict(a=list(left), b=[i for i in range(9) if i not in left])


def normalization(images):
    n = np.prod(images.shape[:-1])
    sums, squares = np.zeros(3), np.zeros(3)
    for start in range(0, len(images), 256):
        batch = images[start:start+256].astype(np.float64) / 255
        sums += batch.sum((0,1,2))
        squares += np.square(batch).sum((0,1,2))
    mean = sums / n
    return dict(mean=mean.tolist(), std=np.sqrt(squares/n - mean**2).tolist())


def native(config, group, classes):
    architecture = config['architecture']
    return ResidualCNN(architecture[group], architecture['blocks_per_stage'], num_classes=len(classes),
                       input_channels=3, input_size=architecture['input_size'], group=group)


def prepare(args, config):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    checksum = digest(args.archive)
    if checksum != SHA256:
        raise ValueError('PathMNIST archive differs from the verified release')
    with np.load(args.archive, allow_pickle=False) as archive:
        images, labels = official_split(archive, 'train')
        _, validation_labels = official_split(archive, 'val')
    counts = np.bincount(labels, minlength=9).tolist()
    validation_counts = np.bincount(validation_labels, minlength=9).tolist()
    split = choose_partition(counts)
    members = ('experiments/pathmnist.py', 'experiments/cifar_campaign.py',
               'experiments/planar/residual.py', 'experiments/planar/residual_merging.py',
               'experiments/planar/data.py', 'experiments/planar/disjoint_tasks.py',
               'training/planar/runtime.py', 'common/engine.py', 'common/runtime.py',
               'jobs/pathmnist.sh', 'third_party/escnn/residual_provenance.json')
    protocol = dict(config=config, dataset='PathMNIST 28×28 release 10519652', url=URL,
                    archive_sha256=checksum, test_evaluated=False, labels=list(LABELS),
                    train_counts=counts, validation_counts=validation_counts, class_partition=split,
                    selection='minimum own-task official validation cross-entropy',
                    normalization=normalization(images),
                    geometry='centered 28→33 bilinear resize; existing odd-grid C4/D4 residual backbone',
                    augmentation='uniform D4 input actions for both cohorts after resize and normalization',
                    parameters={g: {t: sum(p.numel() for p in native(config,g,split[t]).parameters())
                                    for t in split} for g in ('C4','D4')},
                    code_sha256={name:digest(ROOT/name) for name in members})
    for name in members:
        destination = root/'code'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name,destination)
    write_json(root/'protocol.json', protocol)
    print(split, protocol['parameters'], flush=True)


class Specialist(Dataset):
    def __init__(self, images, labels, classes, scaling):
        self.images, self.labels = images, labels
        self.indices = np.flatnonzero(np.isin(labels, classes))
        self.lookup = {label:i for i,label in enumerate(classes)}
        self.mean = torch.tensor(scaling['mean'])[:,None,None]
        self.std = torch.tensor(scaling['std'])[:,None,None]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        image = torch.from_numpy(self.images[index]).permute(2,0,1).float().div_(255)
        return (resize_cifar_tensor(image)-self.mean)/self.std, self.lookup[int(self.labels[index])]


def batches(data, train_cfg, sampler=None):
    return DataLoader(data, batch_size=train_cfg['batch_size'], shuffle=sampler is not None, generator=sampler,
                      num_workers=train_cfg['workers'], pin_memory=True)


@torch.inference_mode()
def gate(model, images, group):
    views = symmetry_actions(group)
    model.eval()
    exported = TensorResidual(model).eval()
    expected = model(images)
    for _, action in views:
        rotated = model(action(images))
        torch.testing.assert_close(rotated, expected, atol=3e-5, rtol=3e-4)
        torch.testing.assert_close(exported(action(images)), rotated, atol=3e-5, rtol=3e-4)
    actions = [item[1] for item in views]
    width = images.shape[-1]
    if width != 33 or not actions:
        raise AssertionError('Expected the verified square-grid input')
    result = hidden(exported, images, group)
    if result['relative_rms'] > 2e-5:
        raise AssertionError(f'Hidden group check failed: {result}')
    return result


def train(args, config):
    root = args.out
    protocol = read(root/'protocol.json')
    if (config != protocol['config'] or digest(args.archive) != protocol['archive_sha256']
            or any(digest(ROOT/file) != expected for file,expected in protocol['code_sha256'].items())):
        raise ValueError('Training inputs differ from the frozen launch protocol')
    group, task, task_index = JOBS[args.index]
    seed = config['seeds'][task_index]
    seed_everything(seed)
    settings = config['training']
    selected = protocol['class_partition'][task]
    output = root/group/'sources'/'pair_0'/task
    output.mkdir(parents=True, exist_ok=True)
    best_path, last_path, complete = (output/name for name in ('best.pt','last.pt','complete.json'))
    if complete.exists():
        if digest(best_path) != read(complete)['checkpoint_sha256']:
            raise ValueError('Completed source checkpoint checksum differs')
        return
    with np.load(args.archive, allow_pickle=False) as archive:
        train_data, validation_data = [
            Specialist(*official_split(archive, split), selected, protocol['normalization'])
            for split in ('train','val')]
    sampler = torch.Generator().manual_seed(seed+1)
    augmentation = torch.Generator().manual_seed(seed+2)
    training, validation = batches(train_data,settings,sampler), batches(validation_data,settings)
    model = native(config,group,selected).cuda()
    optimizer = classification_optimizer(model,settings)
    probe = torch.stack([validation_data[i][0] for i in range(2)]).cuda()
    report = gate(model,probe,group)
    write_json(output/'structural_gate.json', dict(passed=True, hidden=report,
               parameters=sum(p.numel() for p in model.parameters()), source_seed=seed))
    print(f'{group}/{task} symmetry gate passed, training on {len(train_data)} patches', flush=True)
    context = dict(config=config, group=group, task=task, seed=seed, class_ids=selected,
                   protocol_sha256=digest(root/'protocol.json'))
    history, best = [], float('inf')
    if last_path.exists():
        state = torch.load(last_path,weights_only=True,map_location='cpu')
        if any(state[key]!=value for key,value in context.items()):
            raise ValueError('Resume checkpoint differs from the protocol')
        model.load_state_dict(state['state_dict'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        sampler.set_state(state['sampler_rng'])
        augmentation.set_state(state['augmentation_rng'])
        history, best = state['history'], state['best']
    actions = symmetry_actions(group)[:1]
    for epoch in range(len(history)+1,settings['epochs']+1):
        start = time.monotonic()
        lr = epoch_learning_rate(optimizer,settings,epoch)
        metrics = train_epoch(model,training,optimizer,'cuda',augment_d4,augmentation)
        validation_metrics = evaluate_task(model,validation,'cuda',actions)
        history.append(dict(epoch=epoch,learning_rate=lr,seconds=time.monotonic()-start,
                            train=metrics,validation=validation_metrics))
        if validation_metrics['cross_entropy'] < best:
            best = validation_metrics['cross_entropy']
            save_checkpoint(best_path,model,dict(**context, epoch=epoch, validation=validation_metrics))
        save_checkpoint(last_path,model,dict(**context,epoch=epoch,history=history,best=best,
                        optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                        sampler_rng=sampler.get_state(),augmentation_rng=augmentation.get_state()))
        write_json(output/'history.json',history)
        print(f'{group}/{task} epoch {epoch}/{settings["epochs"]}: train {metrics["accuracy"]:.4f}, '
              f'validation {validation_metrics["accuracy"]:.4f} ({history[-1]["seconds"]:.1f}s)',flush=True)
    state = torch.load(best_path,weights_only=True,map_location='cpu')
    model.load_state_dict(state['state_dict'],strict=True)
    repeated = evaluate_task(model,validation,'cuda',actions)
    if abs(repeated['cross_entropy']-best) > 1e-6:
        raise AssertionError('Selected checkpoint failed strict reload evaluation')
    write_json(output/'complete.json',dict(passed=True,epoch=state['epoch'],validation=repeated,
        checkpoint_sha256=digest(best_path),last_sha256=digest(last_path),train_examples=len(train_data),
        validation_examples=len(validation_data),strict_reload=True,test_evaluated=False,
        environment=environment_info(torch.device('cuda')),accelerator=torch.cuda.get_device_name()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','train'))
    parser.add_argument('--config',type=Path,default=Path('configs/pathmnist/paired_sources.json'))
    parser.add_argument('--archive',type=Path,default=Path('data/pathmnist/pathmnist.npz'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--index',type=int,choices=range(4),default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (prepare if args.stage=='prepare' else train)(args,read(args.config))
