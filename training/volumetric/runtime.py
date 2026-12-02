"""Common data loading and resource metadata for voxel models."""
import torch
from torch.utils.data import DataLoader

from common.runtime import environment_info
from training.volumetric.cube import ORDER


def loader(dataset, batch_size, workers=0, generator=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None,
                      generator=generator, num_workers=workers,
                      pin_memory=torch.cuda.is_available())



def runtime(device):
    return dict(**environment_info(device), accelerator=(torch.cuda.get_device_name(device)
                if device.type == 'cuda' else None), precision='float32', group_order=ORDER,
                parameterization='regular lattice kernels', torch_cuda=torch.version.cuda)
