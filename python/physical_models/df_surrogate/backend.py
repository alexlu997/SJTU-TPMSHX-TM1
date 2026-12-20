from functools import lru_cache

METHOD = 'cfd_full_core_3cell_fixed_v2'

def available_methods() -> tuple[str, ...]:
    return (METHOD,)

def resolve_method(method: str | None = None) -> str:
    selected = (METHOD if method is None else method).strip().lower()
    if selected not in available_methods():
        raise ValueError(f'unknown DF method {selected!r}; valid: {available_methods()}')
    return selected

@lru_cache(maxsize=None)
def get_backend(tpms_type: str, method: str):
    if method != METHOD:
        raise ValueError(f"unknown DF method {method!r}; valid: {available_methods()}")
    from .full_core_3cell_fixed_v2 import FullCore3CellFixedDFV2
    return FullCore3CellFixedDFV2(tpms_type)
