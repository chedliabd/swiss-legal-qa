"""Project code package.

This package is intentionally named ``code`` for the project layout, which
shadows Python's standard-library :mod:`code` module when the repository root is
on ``sys.path``. Some third-party libraries import stdlib ``code`` indirectly
(e.g. via ``pdb``), so we expose the stdlib module's public attributes here as a
compatibility shim while still allowing imports such as ``code.config``.
"""
from __future__ import annotations

import importlib.util
import sysconfig
from pathlib import Path

_stdlib_code = Path(sysconfig.get_paths()["stdlib"]) / "code.py"
_spec = importlib.util.spec_from_file_location("_stdlib_code", _stdlib_code)
if _spec and _spec.loader:
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    for _name in dir(_module):
        if _name.startswith("__") and _name not in {"__doc__", "__all__"}:
            continue
        globals().setdefault(_name, getattr(_module, _name))

__all__ = [name for name in globals() if not name.startswith("_")]
