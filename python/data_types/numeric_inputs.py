"""Check numeric inputs before a conversion can discard their type."""
import numpy as np


def reject_boolean(value):
    """Keep real inputs unchanged and reject Boolean values before numeric conversion."""
    if isinstance(value, (bool, np.bool_)) or (isinstance(value, np.ndarray) and value.dtype.kind == 'b'):
        raise TypeError('native result numeric input does not accept bool')
    if isinstance(value, (list, tuple)):
        for item in value:
            reject_boolean(item)
    return value


def non_boolean_float(value):
    """Convert to float after the result input type check."""
    return float(reject_boolean(value))
