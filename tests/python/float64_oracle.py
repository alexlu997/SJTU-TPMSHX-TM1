import numpy as np

def operand(value):
    if isinstance(value, (bool, np.bool_)) or value is None or isinstance(value, (str, bytes)):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return np.asarray(float(value))
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind in 'fiu':
            return array.astype(np.float64)
    return value

def result(value):
    if isinstance(value, tuple):
        return tuple(result(item) for item in value)
    array = np.asarray(value, dtype=np.float64)
    return float(array) if array.ndim == 0 else array

def call(function, *arguments, **keywords):
    converted = [operand(value) for value in arguments]
    named = {key: operand(value) for key, value in keywords.items()}
    return result(function(*converted, **named))

def warning_text(text):
    return text.replace(' encountered in scalar ', ' encountered in ')
