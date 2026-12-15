"""Basic tests for project environment diagnostics and package imports."""

import platform
import sys


def test_python_runtime_is_available() -> None:
    """Confirm tests run under the configured Python interpreter."""
    assert sys.version_info >= (3, 14)
    assert platform.system() == "Windows"


def test_required_packages_import() -> None:
    """Confirm the initial numerical and deep learning packages import."""
    import numpy
    import torch

    assert numpy.__version__
    assert torch.__version__


def test_project_package_imports() -> None:
    """Confirm the src-layout project package is importable."""
    import puzzle_pilot

    assert puzzle_pilot.__version__ == "0.1.0"
