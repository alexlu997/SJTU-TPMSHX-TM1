import numpy as np

def reject_boolean(value):
    if isinstance(value, (bool, np.bool_)) or (isinstance(value, np.ndarray) and value.dtype.kind == 'b'):
        raise TypeError('native numeric input does not accept bool')
    if isinstance(value, (list, tuple)):
        for item in value:
            reject_boolean(item)
    return value

def non_boolean_float(value):
    return float(reject_boolean(value))
