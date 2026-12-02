import importlib
import re
import sys


def test_package_exposes_version():
    package = importlib.import_module("agentic_ai_lab")
    version = package.__version__
    assert isinstance(version, str)
    assert version
    assert re.match(r"^\d+\.\d+\.\d+$", version)


def test_labs_package_imports():
    assert importlib.import_module("labs") is not None


def test_python_version():
    assert sys.version_info >= (3, 12)
