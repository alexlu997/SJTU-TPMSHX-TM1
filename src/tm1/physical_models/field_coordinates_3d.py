from tm1.physical_models._native_gateway import _native_grid

def _port_rectangles(fluid_cfg, cross2_length):
    return _native_grid.rectangles(fluid_cfg, cross2_length)

def _build_partial_masks(fA, dcross1, dcross2, N_cross2):
    return _native_grid.partial_masks(fA, dcross1, dcross2, N_cross2)
