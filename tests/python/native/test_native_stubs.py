from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tm1.cpp_interface import extensions

_STUB_DIR = Path(__file__).resolve().parents[3] / 'src' / 'tm1' / 'cpp_interface'


def _stub_symbols(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


@pytest.mark.parametrize('stage', ('geometry', 'preparation', 'result', 'solver'))
def test_native_stub_matches_loaded_extension_exports(stage: str):
    stub_path = _STUB_DIR / f'_tm1_{stage}.pyi'
    assert stub_path.is_file(), f'missing stub {stub_path}'
    stub_names = _stub_symbols(stub_path)
    mod = extensions.load(stage).module
    live_names = {n for n in dir(mod) if not n.startswith('__')}
    assert stub_names == live_names


def test_preparation_v5_unified_entries():
    mod = extensions.load('preparation').module
    assert mod.INTERFACE_VERSION == 5
    assert callable(mod.prepare_2d)
    assert callable(mod.prepare_3d)
    legacy = [n for n in dir(mod) if n.startswith(('prepare_2d_', 'prepare_3d_'))]
    assert legacy == []
