"""Canonical encoding for the JSONSchema semantics, where 1 == 1.0."""

import json
import math
from typing import Any, Union

# Mypy does not (yet!) support recursive type definitions.
# (and writing a few steps by hand is a DoS attack on the AST walker in Pytest)
JSONType = Union[None, bool, float, str, list, dict[str, Any]]


def _ints_for_integral_floats(value: JSONType) -> JSONType:
    # Integer-valued floats are encoded as integers, to support JSONschema's
    # notion of uniqueness.  We do this by converting the value before encoding,
    # rather than customising the encoder, because that works identically on
    # every Python implementation (the PyPy encoder has no hook for floats).
    if isinstance(value, float):
        assert math.isfinite(value)
        return int(value) if value == int(value) else value
    if isinstance(value, list):
        return [_ints_for_integral_floats(v) for v in value]
    if isinstance(value, dict):
        return {k: _ints_for_integral_floats(v) for k, v in value.items()}
    return value


def encode_canonical_json(value: JSONType) -> str:
    """Canonical form serialiser, for uniqueness testing."""
    return json.dumps(_ints_for_integral_floats(value), sort_keys=True)


def sort_key(value: JSONType) -> tuple[int, float, float | str]:
    """Return a sort key (type, guess, tiebreak) that can compare any JSON value.

    Sorts scalar types before collections, and within each type tries for a
    sensible ordering similar to Hypothesis' idea of simplicity.
    """
    if value is None:
        return (0, 0, 0)
    if isinstance(value, bool):
        return (1, int(value), 0)
    if isinstance(value, (int, float)):
        return (2 if int(value) == value else 3, abs(value), value >= 0)
    type_key = {str: 4, list: 5, dict: 6}[type(value)]
    return (type_key, len(value), encode_canonical_json(value))
