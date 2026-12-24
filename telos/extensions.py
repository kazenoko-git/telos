"""Resolve explicitly requested local Python extensions."""

import importlib


def resolve_callable(spec, role):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"{role} must be a Python module:function")
    function = getattr(importlib.import_module(module), name, None)
    if not callable(function):
        raise ValueError(f"{role} {spec!r} must be callable")
    return function
