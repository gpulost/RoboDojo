from types import SimpleNamespace

import pytest

from robodojo_runtime.mdl_material import _ensure_usd_commands, _verify_mdl_identity


class CreateMdlMaterialPrimCommand:
    pass


class BindMaterialCommand:
    pass


class CreatePrimCommand:
    pass


COMMANDS = SimpleNamespace(CreateMdlMaterialPrimCommand=CreateMdlMaterialPrimCommand,
                           BindMaterialCommand=BindMaterialCommand, CreatePrimCommand=CreatePrimCommand)


class Registry:
    def __init__(self, rows=None):
        self.rows = dict(rows or {})
        self.registered = []

    def get_command_class(self, name):
        return self.rows.get(name)

    def register(self, cls):
        self.registered.append(cls)
        self.rows[cls.__name__.removesuffix('Command')] = cls


def test_missing_commands_are_repaired_without_touching_existing():
    registry = Registry({'CreatePrim': CreatePrimCommand})
    _ensure_usd_commands(registry, COMMANDS)
    assert registry.registered == [CreateMdlMaterialPrimCommand, BindMaterialCommand]
    _ensure_usd_commands(registry, COMMANDS)
    assert len(registry.registered) == 2


def test_wrong_or_ambiguous_registration_is_not_accepted():
    registry = Registry({'CreateMdlMaterialPrim': object()})
    with pytest.raises(RuntimeError, match='unavailable or ambiguous'):
        _ensure_usd_commands(registry, COMMANDS)
    assert registry.registered == []

    class Ambiguous(Registry):
        def get_command_class(self, name):
            return None
    registry = Ambiguous()
    with pytest.raises(RuntimeError, match='unavailable or ambiguous'):
        _ensure_usd_commands(registry, COMMANDS)


def test_mdl_identity_accepts_legacy_string_and_asset_path(tmp_path):
    expected = tmp_path / 'material.mdl'
    expected.write_text('material')
    for asset in (str(expected), SimpleNamespace(path=str(expected), resolvedPath=''),
                  SimpleNamespace(path='ignored', resolvedPath=str(expected))):
        _verify_mdl_identity(asset, 'Wood', str(expected), 'Wood', '/World/Mat')


@pytest.mark.parametrize('asset,name', [(None, 'Wood'), ('', 'Wood'), ('/not/the/file.mdl', 'Wood'), ('/material.mdl', None)])
def test_mdl_identity_rejects_missing_or_wrong_data(asset, name):
    with pytest.raises(RuntimeError, match='identity mismatch'):
        _verify_mdl_identity(asset, name, '/material.mdl', 'Wood', '/World/Mat')
