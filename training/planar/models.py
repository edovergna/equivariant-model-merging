"""Regular planar group spaces and parameter counts."""
from escnn import gspaces


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def planar_space(group):
    group = group.upper()
    if group == "C4":
        return gspaces.rot2dOnR2(N=4)
    if group == "D4":
        return gspaces.flipRot2dOnR2(N=4)
    raise ValueError(f"Unsupported planar symmetry group: {group}")
