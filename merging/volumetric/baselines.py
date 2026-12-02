"""Standing baselines for volumetric specialists."""
import copy

import torch
from torch import nn

from common.evaluation_baselines import REQUIRED, OperatorProjection, field_alignment
from common.reconstruction import reconstruction_error
from merging.volumetric.merge import audit_maps, pearson
from training.volumetric.cube import GROUP, rotate, rotation_group
from training.volumetric.model import FieldNorm
from merging.planar.zipit import ZipMap


METHODS = (*REQUIRED, 'zipit_fit', 'zipit_fit_project')



MAP_IDS = dict(zipit='scalar', zipit_fit='scalar_fit', equizipit='regular', equizipit_fit='regular_fit',
               weight_avg='weight_avg', equiv_align_avg='equiv_align_avg')



PARENTS = dict(zipit_project='zipit', zipit_fit_project='zipit_fit')



def averaging_maps(records, aligned, group=GROUP):
    result = {}
    for key, record in records.items():
        width = len(record['sum']) // 2
        identity = torch.eye(width)
        permutation, metadata = identity, {}
        if aligned:
            indices, metadata = field_alignment(pearson(record)[:width, width:], group)
            permutation = identity[indices]
        m = torch.cat((identity, permutation), 1) / 2
        u = 2 * m.T
        raw = record['product'] / record['count']
        result[key] = ZipMap(m, u, dict(metadata, target_channels=width, samples=record['count'],
                            raw_reconstruction_error=reconstruction_error(raw, m.double(), u.double()),
                            **audit_maps(m.double(), u.double(), True, group)))
    return result



@torch.no_grad()
def project(model, group_name='O'):
    """Project the loaded scalar predecessor in place on a cloned graph."""
    result = copy.deepcopy(model)
    group, rotations = rotation_group(group_name)
    order = group.order
    projector = OperatorProjection(group, tuple(lambda x, g=g: rotate(x, g) for g in rotations))
    for name, module in list(result.named_modules()):
        if result.partial and name.startswith('heads.') and not name.endswith('.decode'):
            continue
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            output_regular = isinstance(module, nn.Conv3d)
            module.weight.copy_(projector.operator(
                module.weight, input_regular=name != 'stem', output_regular=output_regular))
            if module.bias is not None:
                module.bias.copy_(projector.bias(module.bias, regular=output_regular))
        elif type(module) is nn.BatchNorm3d:
            tied = FieldNorm(module.num_features // order, order=order,
                             eps=module.eps, momentum=module.momentum)
            tied = tied.to(module.weight)
            for suffix in ('weight', 'bias'):
                getattr(tied, suffix).copy_(projector.bias(getattr(module, suffix), regular=True)[::order])
            parent, _, key = name.rpartition('.')
            setattr(result.get_submodule(parent), key, tied)
    return result



def atomic_torch_save(payload, path):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)
