"""Public standing methods and dependency order."""

METHODS = (
    'source_a', 'source_b', 'ensemble', 'zipit', 'weight_avg',
    'equiv_align_avg', 'zipit_project', 'equizipit', 'equizipit_fit',
    'zipit_fit', 'zipit_fit_project',
)
PARENTS = {'zipit_project': 'zipit', 'zipit_fit_project': 'zipit_fit'}


def selected_methods(requested=None):
    if requested is None:
        return METHODS
    chosen = set(requested)
    if not chosen or chosen.difference(METHODS):
        raise ValueError(f'Unsupported methods: {sorted(chosen.difference(METHODS))}')
    chosen.update(PARENTS[method] for method in PARENTS if method in chosen)
    # A fitted scalar projection is evaluated after its scalar predecessor.
    return tuple(method for method in METHODS if method in chosen)
