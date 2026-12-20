"""Freeze effective run overrides without changing the process environment."""
import os

from tm1.data_types.numeric_inputs import non_boolean_float


RUN_OVERRIDES = (
    'TPMSHX_P_IN_SHOOT',
    'TPMSHX_VAR_RHOCP', 'TPMSHX_SCO2_COMPRESSIBLE',
    'TPMSHX_PHASE_A', 'TPMSHX_PHASE_C', 'TPMSHX_CHI_S',
)


def capture_environment():
    return {name: os.environ.get(name) for name in RUN_OVERRIDES}


def run_environment(cfg, name, default=None):
    source = cfg['_environment'] if cfg is not None and '_environment' in cfg else os.environ
    value = source.get(name)
    return default if value is None else value


def require_f2_mode(mode):
    """Keep the serialized selector explicit after retiring legacy convergence."""
    if mode not in (None, 'f2'):
        raise ValueError(
            f"convergence_mode must be 'f2', got {mode!r}; "
            "the legacy mass/velocity exit has been retired")
    return 'f2'


def _resolve_chi_s(chi_s=None):
    """Resolve an explicit value before the current environment setting."""
    if chi_s is not None:
        return non_boolean_float(chi_s)
    value = os.environ.get('TPMSHX_CHI_S')
    return None if value is None else float(value)
