"""Vectorized evaluation of the regular-only orbit-Ward candidate set.

A legal identification joins two regular cluster orbits with a right alignment.
Within-orbit identifications create stabilizers and are inadmissible. Every legal
proposal therefore removes exactly |G| coordinates. This implementation evaluates
the same Ward objective as orbit_ward, without enumerating duplicate translates.
"""
import numpy as np
import torch
from experiments.planar.finite_group import planar_group
from merging.planar.zipit import ZipMap


def regular_orbit_ward(correlation, target, group_name='C4'):
    return match_partition(correlation, target, group_name=group_name)


def match_partition(correlation, target, *, group_name=None, group=None, criterion='ward'):
    """Rank the same legal merges by Ward or average-link Pearson.

    Without a group, each field consists of a single scalar coordinate.
    """
    if criterion not in ('ward', 'average_pearson'):
        raise ValueError('Expected ward or average_pearson')
    if group is not None and group_name is not None:
        raise ValueError('Specify a group table or a planar group name')
    if group_name is not None:
        group = planar_group(group_name)
    shifts = group.multiplication.numpy() if group is not None else np.zeros((1, 1), dtype=int)
    order = len(shifts)
    product = correlation.detach().double().cpu().numpy().copy()
    n = len(product)
    if product.shape != (n,n) or n % order or target % order or not 0 < target <= n:
        raise ValueError('Expected source and target widths containing complete regular fields')
    if not np.isfinite(product).all() or not np.allclose(product,product.T,atol=1e-8):
        raise ValueError('Expected a finite symmetric calibration correlation')
    clusters = [[i] for i in range(n)]
    sizes = np.ones(n//order)
    history = []
    while len(clusters) > target:
        fields = len(sizes)
        blocks = product.reshape(fields,order,fields,order)
        trace = np.diag(product).reshape(fields,order).sum(1)
        scores = np.full((fields,fields,order),np.inf)
        for q in range(order):
            cross = sum(blocks[:,g,:,shifts[g,q]] for g in range(order))
            if criterion == 'ward':
                # Include both directions as in the exhaustive reference objective.
                reverse = sum(blocks[:,shifts[g,q],:,g].T for g in range(order))
                scores[:,:,q] = (
                    trace[:,None]/sizes[:,None] + trace[None,:]/sizes[None,:]
                    - (trace[:,None] + trace[None,:] + cross + reverse)
                    / (sizes[:,None] + sizes[None,:])
                ) / order
            else:
                scores[:,:,q] = -cross / (order * sizes[:,None] * sizes[None,:])
        scores[np.tril_indices(fields)] = np.inf
        left,right,q = np.unravel_index(np.argmin(scores),scores.shape)
        a = order*left + np.arange(order)
        b = order*right + shifts[:,q]
        selected = float(scores[left,right,q])
        for i,j in zip(a,b): clusters[i].extend(clusters[j])
        product[a,:] += product[b,:]
        product[:,a] += product[:,b]
        keep = np.ones(len(product),dtype=bool);keep[b]=False
        product = product[np.ix_(keep,keep)]
        clusters = [members for i,members in enumerate(clusters) if keep[i]]
        sizes[left] += sizes[right];sizes=np.delete(sizes,right)
        step = dict(coordinate_reduction=order)
        if criterion == 'ward':
            step['delta_standardized_sse'] = selected * order
        else:
            step['average_pearson'] = -selected
        history.append(step)
    u=torch.zeros(n,target)
    for j,members in enumerate(clusters):u[members,j]=1
    m=(u/u.sum(0)).T
    objective = ('increase in standardized reconstruction SSE per removed coordinate'
                 if criterion == 'ward' else 'mean cross-cluster Pearson correlation')
    matcher = 'orbit-closed' if group is not None else 'unrestricted scalar'
    name = 'Ward' if criterion == 'ward' else 'average-link Pearson'
    if group is not None and criterion == 'ward':
        name += ' (vectorized regular candidate evaluation)'
    return ZipMap(m,u,dict(matcher=f'{matcher} {name}', regular_only=group is not None,
        objective=objective, orbit_sizes=[order]*(target//order),
        cluster_sizes=[len(c) for c in clusters], history=history))
