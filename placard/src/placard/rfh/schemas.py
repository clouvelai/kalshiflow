"""Load the RFH JSON Schemas shipped with this package and validate objects against them."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).parent / "schemas"
NAMES = ("common", "manifest", "request", "task", "proof", "receipt")


@lru_cache(maxsize=1)
def _registry() -> tuple[Registry, dict[str, dict]]:
    docs = {n: json.loads((SCHEMA_DIR / f"{n}.schema.json").read_text()) for n in NAMES}
    registry = Registry()
    for doc in docs.values():
        resource = Resource.from_contents(doc)
        registry = registry.with_resource(doc["$id"], resource)
    return registry, docs


def schema(name: str) -> dict:
    return _registry()[1][name]


@lru_cache(maxsize=None)
def validator(name: str) -> Draft202012Validator:
    registry, docs = _registry()
    return Draft202012Validator(docs[name], registry=registry, format_checker=FormatChecker())


def errors(name: str, obj) -> list[str]:
    """Human-readable validation errors, empty when the object is valid."""
    out = []
    for err in sorted(validator(name).iter_errors(obj), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in err.absolute_path) or "(root)"
        out.append(f"{where}: {err.message}")
    return out
