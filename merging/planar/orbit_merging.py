"""Finite-group-invariant coordinate partitions with permutation-compatible nonlinearities.

Unlike whole-field clustering, output orbits may be smaller than regular fields.
All maps remain literal coordinate averages/copies. The greedy objective is
Ward reconstruction loss on standardized activation correlations, not ZipIt's
alpha/beta recurrence. A regular-only control uses exactly the same objective.
"""

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from common.finite_group import planar_group, quotient_types, quotient_rank_reachable
from merging.planar.zipit import ZipMap


def action_orbits(action):
    if action.ndim == 3:
        permutations = action.argmax(1)
        remaining, orbits = set(range(action.shape[1])), []
        while remaining:
            start = min(remaining)
            orbit = sorted(set(permutations[:, start].tolist()))
            if start not in orbit or not set(orbit) <= remaining:
                raise ValueError("Matrices do not describe a complete group action")
            remaining.difference_update(orbit)
            orbits.append(orbit)
        return orbits
    permutation = action.argmax(0).tolist()
    remaining = set(range(len(permutation)))
    orbits = []
    while remaining:
        start = min(remaining)
        orbit, current = [], start
        while current not in orbit:
            orbit.append(current)
            current = permutation[current]
        if current != start:
            raise ValueError("Expected a permutation action")
        remaining.difference_update(orbit)
        orbits.append(orbit)
    return orbits


def quotient_action(unmerge, element=1, group_name="C4"):
    width = unmerge.shape[0]
    group = planar_group(group_name)
    rho = torch.kron(
        torch.eye(width // group.order, dtype=unmerge.dtype, device=unmerge.device),
        group.left_regular_matrix(element).to(unmerge),
    )
    m = (unmerge / unmerge.sum(0, keepdim=True)).T
    action = m @ rho @ unmerge
    if not torch.allclose(rho @ unmerge, unmerge @ action, atol=1e-6, rtol=0):
        raise ValueError("Partition has no consistent induced group action")
    if not torch.allclose(
        action @ action.T,
        torch.eye(len(action), dtype=action.dtype, device=action.device),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Induced action is not a permutation")
    return action


def quotient_actions(unmerge, group_name):
    """Every group matrix, not just a rotation generator."""
    # A valid partition induces exact 0/1 permutations. Float32 averaging of
    # clusters of size seven can instead produce 1.000000119; validate in
    # double precision and store the exact combinatorial action.
    return torch.stack(
        [
            quotient_action(unmerge.double(), g, group_name).round().to(unmerge)
            for g in range(planar_group(group_name).order)
        ]
    )


def audit_partition_map(merge, unmerge, group_name):
    """Audit a saved partition without assuming its output is regular or closed.

    Free output orbits are reordered by g -> g*representative before checking
    the regular-kernel formula M[(a,g),(b,h)] = K[a,b,g^-1 h].
    """
    group = planar_group(group_name)
    m, u = merge.detach().double().cpu(), unmerge.detach().double().cpu()
    n, k = u.shape
    if m.shape != (k, n) or n % group.order or not torch.isfinite(m).all():
        raise ValueError("Expected finite maps with complete regular source fields")
    owners = u.argmax(1)
    indicators = torch.nn.functional.one_hot(owners, k).double()
    sizes = indicators.sum(0)
    if not torch.equal(u, indicators) or (sizes == 0).any():
        raise ValueError("Unmerge must copy to a nonempty disjoint partition")
    if (m * (1 - u.T)).abs().max() > 1e-12 or (m.square().sum(1) == 0).any():
        raise ValueError("Merge rows must have disjoint support matching the partition")
    mean = (u / sizes).T
    representatives = torch.tensor([torch.where(owners == i)[0][0] for i in range(k)])
    offsets = group.order * torch.arange(n // group.order)[:, None]
    pushes = [(offsets + group.multiplication[g]).flatten() for g in range(group.order)]
    output_pushes = [owners[p[representatives]] for p in pushes]
    closed = all(torch.equal(owners[p], q[owners]) for p, q in zip(pushes, output_pushes))
    # U^dagger rho U is only a candidate action until closure is established.
    actions = [mean @ u[p.argsort()] for p in pushes]
    result = dict(
        input_coordinates=n,
        output_coordinates=k,
        partition_closed=closed,
        exact_mean_max_error=float((m - mean).abs().max()),
        copying_pseudoinverse_max_error=float((m.T / m.square().sum(1) - u).abs().max()),
        merge_unmerge_identity_max_error=float((m @ u - torch.eye(k)).abs().max()),
        unmerge_intertwiner_max_error=max(
            float((u[p.argsort()] - u @ a).abs().max()) for p, a in zip(pushes, actions)
        ),
        merge_intertwiner_max_error=max(
            float((m[:, p] - a @ m).abs().max()) for p, a in zip(pushes, actions)
        ),
        group_law_exact=None,
        output_orbit_sizes=None,
        fiber_action_kernel=None,
        regular_weight_sharing=None,
    )
    if not closed:
        return result
    result["group_law_exact"] = all(
        torch.equal(output_pushes[g][output_pushes[h]], output_pushes[group.multiply(g, h)])
        for g in range(group.order)
        for h in range(group.order)
    )
    result["fiber_action_kernel"] = [
        g for g, p in enumerate(output_pushes) if torch.equal(p, torch.arange(k))
    ]
    remaining, orbits = set(range(k)), []
    while remaining:
        representative = min(remaining)
        orbit = sorted({int(p[representative]) for p in output_pushes})
        remaining.difference_update(orbit)
        stabilizer = [
            g for g, p in enumerate(output_pushes) if int(p[representative]) == representative
        ]
        orbits.append(dict(representative=representative, members=orbit, stabilizer=stabilizer))
    result["output_orbit_sizes"] = [len(o["members"]) for o in orbits]
    result["output_orbits"] = orbits
    result["representative_row_generation_max_error"] = max(
        float(
            (
                m[int(output_pushes[g][o["representative"]])]
                - m[o["representative"], pushes[g].argsort()]
            )
            .abs()
            .max()
        )
        for o in orbits
        for g in range(group.order)
    )
    result["stabilizer_row_invariance_max_error"] = max(
        float((m[o["representative"], pushes[g]] - m[o["representative"]]).abs().max())
        for o in orbits
        for g in o["stabilizer"]
    )
    if all(len(o["members"]) == group.order for o in orbits):
        order = [int(p[o["representative"]]) for o in orbits for p in output_pushes]
        # Field-major source order is already canonical; only output rows move.
        blocks = m[order].reshape(-1, group.order, n // group.order, group.order)
        expected = torch.stack(
            [blocks[:, 0, :, group.multiplication[group.inverse(g)]] for g in range(group.order)],
            1,
        )
        result["regular_weight_sharing"] = dict(
            applicable=True,
            merge_max_error=float((blocks - expected).abs().max()),
            output_reordering=order,
        )
        blocks = u[:, order].reshape(n // group.order, group.order, -1, group.order)
        expected = torch.stack(
            [blocks[:, 0, :, group.multiplication[group.inverse(g)]] for g in range(group.order)],
            1,
        )
        result["regular_weight_sharing"]["unmerge_max_error"] = float(
            (blocks - expected).abs().max()
        )
    else:
        result["regular_weight_sharing"] = dict(
            applicable=False,
            reason="output contains nonregular orbits; use induced action",
        )
    return result


@lru_cache(None)
def reachable(n1, n2, n4, target):
    """Ranks of C4-set quotients; prevents a greedy step stranding the budget."""
    for k4 in range(min(n4, target // 4) + 1):
        for k2 in range(min(n4 + n2 - k4, (target - 4 * k4) // 2) + 1):
            k1 = target - 4 * k4 - 2 * k2
            if k4 + k2 + k1 > n1 + n2 + n4:
                continue
            if n1 and not k1:
                continue
            if n2 and not (k1 or k2):
                continue
            if n4 and not (k1 or k2 or k4):
                continue
            return True
    return False


def orbit_ward(correlation, target, regular_only=False, group_name="C4"):
    """Coarsen coordinate clusters by all group translates of an identification."""
    group = planar_group(group_name)
    catalog = quotient_types(group_name) if group_name == "D4" else None
    c = correlation.detach().double().cpu().numpy()
    n = len(c)
    if c.shape != (n, n) or n % group.order or not 0 < target <= n:
        raise ValueError("Expected complete source fields and a valid target")
    offsets = group.order * np.arange(n // group.order)[:, None]
    source_translations = [
        (offsets + group.multiplication[g].numpy()).reshape(-1) for g in range(group.order)
    ]
    # For a valid initial partition, ordinary coordinates each form a singleton.
    clusters = [np.array([i]) for i in range(n)]
    history = []
    while len(clusters) > target:
        k = len(clusters)
        labels = np.empty(n, dtype=int)
        for index, members in enumerate(clusters):
            labels[members] = index
        representatives = np.array([members[0] for members in clusters])
        translations = [labels[t[representatives]] for t in source_translations]
        sizes = np.array([len(members) for members in clusters])
        products = np.array([[c[np.ix_(a, b)].sum() for b in clusters] for a in clusters])
        current_orbits = []
        seen = set()
        for i in range(k):
            if i not in seen:
                orbit = set(int(t[i]) for t in translations)
                seen.update(orbit)
                current_orbits.append(orbit)
        if catalog is None:
            base_counts = {d: sum(len(o) == d for o in current_orbits) for d in (1, 2, 4)}
        else:

            def orbit_type(start, owners=None):
                stabilized = tuple(
                    g
                    for g, t in enumerate(translations)
                    if (int(t[start]) if owners is None else owners[int(t[start])]) == start
                )
                return catalog["lookup"][stabilized]

            current_types = {min(o): orbit_type(min(o)) for o in current_orbits}
            base_counts = {
                d: sum(t == d for t in current_types.values()) for d in range(len(catalog["sizes"]))
            }
        best, seen_proposals = None, set()
        for left in range(k):
            for right in range(left + 1, k):
                parent = {}

                def find(i):
                    parent.setdefault(i, i)
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                for t in translations:
                    a, b = find(int(t[left])), find(int(t[right]))
                    if a != b:
                        parent[max(a, b)] = min(a, b)
                components = {}
                for i in list(parent):
                    components.setdefault(find(i), []).append(i)
                components = tuple(
                    sorted(tuple(sorted(v)) for v in components.values() if len(v) > 1)
                )
                if components in seen_proposals:
                    continue
                seen_proposals.add(components)
                reduction = sum(len(component) - 1 for component in components)
                if k - reduction < target:
                    continue
                changed = {i for component in components for i in component}
                affected = [orbit for orbit in current_orbits if orbit & changed]
                # Compute orbit sizes of the changed quotient without scanning
                # unaffected coordinates for every proposal.
                owners = {i: min(component) for component in components for i in component}
                new_nodes = {owners[i] for i in changed}
                new_orbits = []
                new_types = []
                while new_nodes:
                    start = min(new_nodes)
                    orbit = {owners[int(t[start])] for t in translations}
                    new_nodes.difference_update(orbit)
                    new_orbits.append(orbit)
                    if catalog is not None:
                        new_types.append(orbit_type(start, owners))
                if catalog is None:
                    counts = {
                        d: base_counts[d]
                        - sum(len(o) == d for o in affected)
                        + sum(len(o) == d for o in new_orbits)
                        for d in (1, 2, 4)
                    }
                    if regular_only and (counts[1] or counts[2]):
                        continue
                    if not reachable(counts[1], counts[2], counts[4], target):
                        continue
                else:
                    counts = tuple(
                        base_counts[d]
                        - sum(current_types[min(o)] == d for o in affected)
                        + new_types.count(d)
                        for d in range(len(catalog["sizes"]))
                    )
                    if regular_only:
                        if target % group.order or any(
                            count and size != group.order
                            for count, size in zip(counts, catalog["sizes"])
                        ):
                            continue
                    elif not quotient_rank_reachable(counts, target, group_name):
                        continue
                loss = 0.0
                for component in components:
                    ids = list(component)
                    loss += sum(products[i, i] / sizes[i] for i in ids)
                    loss -= products[np.ix_(ids, ids)].sum() / sizes[ids].sum()
                ranked = (loss / reduction, loss, components)
                if best is None or ranked[:2] < best[:2]:
                    best = ranked
        if best is None:
            raise RuntimeError("No orbit-consistent coarsening reaches the requested width")
        _, loss, components = best
        removed = {i for component in components for i in component}
        replacements = {
            min(component): np.concatenate([clusters[i] for i in component])
            for component in components
        }
        clusters = [
            replacements[i] if i in replacements else clusters[i]
            for i in range(k)
            if i not in removed or i in replacements
        ]
        history.append(
            dict(delta_standardized_sse=float(loss), coordinate_reduction=k - len(clusters))
        )
    u = torch.zeros(n, target)
    for i, members in enumerate(clusters):
        u[members, i] = 1
    m = (u / u.sum(0, keepdim=True)).T
    action = quotient_action(u) if group_name == "C4" else quotient_actions(u, group_name)
    orbits = action_orbits(action)
    return ZipMap(
        m,
        u,
        dict(
            matcher="orbit-closed Ward",
            regular_only=regular_only,
            objective="increase in standardized reconstruction SSE per removed coordinate",
            orbit_sizes=[len(o) for o in orbits],
            cluster_sizes=[len(c) for c in clusters],
            history=history,
        ),
    )


def dense_map_checks(merge, unmerge, actions, group_name):
    """Check dense maps against an explicitly assigned output permutation action."""
    group = planar_group(group_name)
    m, u, a = merge.double().cpu(), unmerge.double().cpu(), actions.double().cpu()
    if a.shape != (group.order, len(m), len(m)):
        raise ValueError("Expected one output action for every group element")
    torch.testing.assert_close(a, a.round(), atol=1e-12, rtol=0)
    if (
        a.min() < 0
        or not torch.allclose(a.sum(1), torch.ones(group.order, len(m), dtype=a.dtype))
        or not torch.allclose(a.sum(2), torch.ones(group.order, len(m), dtype=a.dtype))
    ):
        raise ValueError("Dense-map adapter requires permutation output actions")
    residual = 0.0
    for g in range(group.order):
        rho = torch.kron(
            torch.eye(m.shape[1] // group.order), group.left_regular_matrix(g)
        ).double()
        residual = max(
            residual,
            float((m @ rho - a[g] @ m).abs().max()),
            float((rho @ u - u @ a[g]).abs().max()),
        )
        for h in range(group.order):
            torch.testing.assert_close(a[g] @ a[h], a[group.multiply(g, h)], atol=1e-12, rtol=0)
    result = dict(
        intertwiner_max_error=residual,
        merge_unmerge_identity_max_error=float((m @ u - torch.eye(len(m))).abs().max()),
        pseudoinverse_max_error=float((torch.linalg.pinv(m, rtol=1e-12) - u).abs().max()),
    )
    if not all(torch.isfinite(t).all() for t in (m, u, a)) or residual > 2e-6:
        raise AssertionError(f"Dense map does not intertwine assigned actions: {result}")
    if result["merge_unmerge_identity_max_error"] > 2e-5:
        raise AssertionError(f"Dense map lost full row rank: {result}")
    return result


def fit_equivariant_decoder(record, reference, group_name, strength=1.0, ridge=1e-4):
    """Fit a dense decoder while anchoring coordinates to frozen cluster means.

    Q is the group-averaged, uncentered calibration second moment. For the
    original mean/copy maps M0,U0 and P0=U0 M0, solve
        D = U0 + t (I-P0) Q M0^T (M0 Q M0^T + lambda I)^-1.
    Thus M0 D=I, D intertwines the SAME output action, and M=D^dagger.
    This fits residual reconstruction, not task labels or network parameters.
    """
    from merging.reconstruction import fit_decoder, reconstruction_error

    group = planar_group(group_name)
    u0 = reference.unmerge.double().cpu()
    actions = quotient_actions(u0, group_name)
    m0 = (u0 / u0.sum(0)).T
    q_raw = record["product"].double().cpu() / record["count"]
    n, k = u0.shape
    if q_raw.shape != (n, n):
        raise ValueError("Calibration moment shape differs from frozen maps")
    offsets = group.order * torch.arange(n // group.order)[:, None]
    pulls = [(offsets + group.left_action_indices(g)).flatten() for g in range(group.order)]
    q = sum(q_raw[p][:, p] for p in pulls) / group.order
    m, u, fitted = fit_decoder(q, u0, strength, ridge)
    checks = dense_map_checks(m.float(), u.float(), actions, group_name)
    metadata = dict(
        matcher="anchored equivariant residual regression",
        strength=strength,
        relative_ridge=ridge,
        absolute_ridge=fitted["absolute_ridge"],
        output_action="frozen mixed Ward",
        objective="uncentered raw-activation reconstruction; group-averaged second moments",
        baseline_group_reconstruction_mse_ratio=fitted["baseline_reconstruction_mse_ratio"],
        fitted_group_reconstruction_mse_ratio=fitted["fitted_reconstruction_mse_ratio"],
        baseline_raw_reconstruction_mse_ratio=reconstruction_error(q_raw, m0, u0),
        fitted_raw_reconstruction_mse_ratio=reconstruction_error(q_raw, m, u),
        anchored_decoder_mse_ratio=fitted["anchored_decoder_mse_ratio"],
        decoder_condition_number=fitted["decoder_condition_number"],
        moment_symmetrization_relative_norm=float(
            (q - q_raw).norm() / q_raw.norm().clamp_min(1e-30)
        ),
        **checks,
    )
    return ZipMap(m.float(), u.float(), metadata)


class OrbitBatchNorm(nn.Module):
    """Normalize jointly over coordinates in each permutation orbit and space."""

    def __init__(self, orbits, source):
        super().__init__()
        self.banks = nn.ModuleDict()
        self.width = sum(map(len, orbits))
        for size in sorted({len(orbit) for orbit in orbits}):
            selected = [orbit for orbit in orbits if len(orbit) == size]
            indices = torch.tensor(
                [i for orbit in selected for i in orbit], device=source.weight.device
            )
            self.register_buffer(f"indices_{size}", indices)
            bank = nn.BatchNorm3d(
                len(selected),
                eps=source.eps,
                momentum=source.momentum,
                device=source.weight.device,
                dtype=source.weight.dtype,
            )
            with torch.no_grad():
                for name in ("weight", "bias", "running_mean", "running_var"):
                    values = (
                        getattr(source, name)
                        .index_select(0, indices)
                        .reshape(len(selected), size)
                        .mean(1)
                    )
                    getattr(bank, name).copy_(values)
                bank.num_batches_tracked.copy_(source.num_batches_tracked)
            self.banks[str(size)] = bank

    def forward(self, value):
        result = torch.zeros_like(value)
        for size, bank in self.banks.items():
            size = int(size)
            indices = getattr(self, f"indices_{size}")
            selected = value.index_select(1, indices)
            normalized = bank(
                selected.reshape(len(value), len(indices) // size, size, *value.shape[2:])
            )
            result = result.index_copy(1, indices, normalized.reshape_as(selected))
        return result
