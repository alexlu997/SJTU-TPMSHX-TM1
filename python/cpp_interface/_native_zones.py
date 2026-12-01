"""Call native zone assignment."""
import numpy as np

from . import _native_geometry as geometry
from ._native_values import count


def assign(kind, nx, ny, rows, *, axis=1, domain=1., dx=None, dy=None):
    """Return the int32 zone label of each (x, y) cell."""
    nx, ny = geometry._resolution(nx), geometry._resolution(ny)
    if any(len(row) != 4 for row in rows):
        raise ValueError('zone bounds must have four values per row')
    bounds = [tuple(geometry._scalar(value) for value in row) for row in rows]
    output = np.empty((nx, ny), dtype=np.int32)
    geometry._call('zone_ids', count(kind, name='kind'), nx, ny, count(axis, name='axis'),
                   geometry._scalar(domain), bounds, None if dx is None else geometry._array(dx),
                   None if dy is None else geometry._array(dy), output)
    return output
