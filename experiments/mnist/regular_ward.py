"""Vectorized evaluation of the regular-only orbit-Ward candidate set.

A legal identification joins two regular cluster orbits with a right alignment.
Within-orbit identifications create stabilizers and are inadmissible. Every legal
proposal therefore removes exactly |G| coordinates. This implementation evaluates
the same Ward objective as orbit_ward, without enumerating duplicate translates.
"""
import numpy as np
import torch
from experiments.mnist.finite_group import planar_group
from experiments.mnist.zipit import ZipMap


def regular_orbit_ward(correlation, target, group_name='C4'):
    group = planar_group(group_name)
    order = group.order
    product = correlation.detach().double().cpu().numpy().copy()
    n = len(product)
    if product.shape != (n,n) or n % order or target % order or not 0 < target <= n:
        raise ValueError('Expected source and target widths containing complete regular fields')
    if not np.isfinite(product).all() or not np.allclose(product,product.T,atol=1e-8):
        raise ValueError('Expected a finite symmetric calibration correlation')
    clusters = [[i] for i in range(n)]
    sizes = np.ones(n//order)
    shifts = group.multiplication.numpy()
    history = []
    while len(clusters) > target:
        fields = len(sizes)
        blocks = product.reshape(fields,order,fields,order)
        trace = np.diag(product).reshape(fields,order).sum(1)
        scores = np.full((fields,fields,order),np.inf)
        for q in range(order):
            cross = sum(blocks[:,g,:,shifts[g,q]] for g in range(order))
            # Include both orientations explicitly, as in the reference objective.
            reverse = sum(blocks[:,shifts[g,q],:,g].T for g in range(order))
            loss = trace[:,None]/sizes[:,None]+trace[None,:]/sizes[None,:]
            loss -= (trace[:,None]+trace[None,:]+cross+reverse)/(sizes[:,None]+sizes[None,:])
            scores[:,:,q] = loss/order
        scores[np.tril_indices(fields)] = np.inf
        left,right,q = np.unravel_index(np.argmin(scores),scores.shape)
        a = order*left + np.arange(order)
        b = order*right + shifts[:,q]
        loss = float(scores[left,right,q]*order)
        for i,j in zip(a,b): clusters[i].extend(clusters[j])
        product[a,:] += product[b,:]
        product[:,a] += product[:,b]
        keep = np.ones(len(product),dtype=bool);keep[b]=False
        product = product[np.ix_(keep,keep)]
        clusters = [members for i,members in enumerate(clusters) if keep[i]]
        sizes[left] += sizes[right];sizes=np.delete(sizes,right)
        history.append(dict(delta_standardized_sse=loss,coordinate_reduction=order))
    u=torch.zeros(n,target)
    for j,members in enumerate(clusters):u[members,j]=1
    m=(u/u.sum(0)).T
    return ZipMap(m,u,dict(matcher='orbit-closed Ward (vectorized regular candidate evaluation)',
        regular_only=True,objective='increase in standardized reconstruction SSE per removed coordinate',
        orbit_sizes=[order]*(target//order),cluster_sizes=[len(c) for c in clusters],history=history))
