import importlib

import landlens


def test_version_is_string() -> None:
    assert isinstance(landlens.__version__, str)
    assert landlens.__version__.count(".") == 2


def test_submodules_import() -> None:
    for name in ("config", "naming", "seed", "tracking", "data.synthetic"):
        importlib.import_module(f"landlens.{name}")
