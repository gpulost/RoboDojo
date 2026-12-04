import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robodojo_runtime.isaac_mdl_cache import BASE_URL, MATERIAL_FILES, install_mdl_cache


def test_unset_keeps_kit_resolver(monkeypatch):
    monkeypatch.delenv("ROBODOJO_ISAAC_MDL_CACHE", raising=False)
    assert install_mdl_cache() is None


def test_incomplete_cache_lists_missing_file_before_registering(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBODOJO_ISAAC_MDL_CACHE", str(tmp_path))
    for name in MATERIAL_FILES[:-1]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source")
    with pytest.raises(FileNotFoundError, match="Plastic_ABS.mdl"):
        install_mdl_cache()


def test_owned_url_aliases_removed_on_close_and_partial_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBODOJO_ISAAC_MDL_CACHE", str(tmp_path))
    for name in MATERIAL_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source")
    aliases = {}
    client = SimpleNamespace(set_alias=Mock())
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(client=client))
    monkeypatch.setitem(sys.modules, "omni.client", client)

    def assign(url, target):
        if target is None:
            del aliases[url]
        else:
            aliases[url] = target

    client.set_alias.side_effect = assign
    stack = install_mdl_cache()
    assert aliases == {BASE_URL + name: str(tmp_path / name) for name in MATERIAL_FILES}
    stack.close()
    assert not aliases

    def fail_during_install(url, target):
        if url == BASE_URL + MATERIAL_FILES[-1] and target:
            raise RuntimeError("registration failed")
        assign(url, target)

    client.set_alias.side_effect = fail_during_install
    with pytest.raises(RuntimeError, match="registration failed"):
        install_mdl_cache()
    assert not aliases
