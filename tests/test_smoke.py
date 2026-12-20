"""The package and all of its modules import."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "src",
        "src.utils",
        "src.data.schemas",
        "src.retrieval.interfaces",
        "src.evaluation.metrics",
    ],
)
def test_module_imports(module):
    assert importlib.import_module(module)
