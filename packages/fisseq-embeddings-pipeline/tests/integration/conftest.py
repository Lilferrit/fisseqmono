"""Skip the integration suite where it can't run: every test drives a real
`nextflow run -profile local` subprocess."""

from __future__ import annotations

import shutil

import pytest


def pytest_collection_modifyitems(config, items):
    if shutil.which("nextflow") is not None:
        return
    skip = pytest.mark.skip(
        reason="nextflow not on PATH -- see tests/integration/test_integration.py"
    )
    for item in items:
        item.add_marker(skip)
