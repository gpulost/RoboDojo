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


def test_fluid_binds_requested_mdl_with_cold_commands(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path
    import sys
    from unittest.mock import MagicMock, call

    omni, pxr, scene_utils = MagicMock(), MagicMock(), MagicMock()
    commands = omni.kit.commands
    registry = Registry()
    commands.get_command_class.side_effect = registry.get_command_class
    commands.register.side_effect = registry.register
    commands.execute.return_value = (True, None)
    omni.usd.commands.usd_commands = COMMANDS
    modules = {
        "omni": omni, "omni.kit": omni.kit, "omni.kit.commands": commands,
        "omni.usd": omni.usd, "omni.usd.commands": omni.usd.commands,
        "omni.usd.commands.usd_commands": COMMANDS, "omni.physx.scripts": omni.physx.scripts,
        "isaacsim.replicator.behavior.utils.scene_utils": scene_utils,
        "isaacsim.core.utils.prims": MagicMock(), "isaacsim.core.utils.stage": MagicMock(),
        "isaacsim.core.utils.string": MagicMock(), "pxr": pxr, "carb": MagicMock(),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = Path(__file__).parents[1] / "robodojo_runtime/_source/env/scene_manager/objects/fluid.py"
    spec = importlib.util.spec_from_file_location("test_fluid_runtime", source)
    fluid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fluid)
    system, prototype = "/ParticleSystem", "/World/Fluid/particles/particlePrototype0"
    material = "/World/Fluid/Looks/material"
    mdl = str(tmp_path / "Linen_Blue.mdl")
    fluid.is_prim_path_valid.side_effect = lambda path: path == prototype
    fluid.find_unique_string_name.return_value = material
    stage = omni.usd.get_context.return_value.get_stage.return_value
    actor = SimpleNamespace(prim_path="/World/Fluid", stage=stage, physics_cfg={},
                            instance_config={"visual": {"visual_mdl_path": mdl}},
                            particle_system_path=system, particle_prototype_path=prototype)
    shader = pxr.UsdShade.Shader.return_value
    shader.GetSourceAsset.return_value = SimpleNamespace(path=mdl, resolvedPath="")
    shader.GetSourceAssetSubIdentifier.return_value = "Linen_Blue"
    created = scene_utils.create_mdl_material.return_value
    created.GetPath.return_value = material
    pxr.UsdShade.MaterialBindingAPI.return_value.ComputeBoundMaterial.return_value = (created, None)

    fluid.FluidObject._apply_material(actor)

    assert registry.registered == [CreateMdlMaterialPrimCommand, BindMaterialCommand, CreatePrimCommand]
    scene_utils.create_mdl_material.assert_called_once_with(mdl, "Linen_Blue", material)
    assert commands.execute.call_args_list == [
        call("BindMaterialCommand", prim_path=system, material_path=material),
        call("BindMaterialCommand", prim_path=prototype, material_path=material),
    ]
    pbd = omni.physx.scripts.particleUtils.add_pbd_particle_material.call_args
    assert pbd.kwargs["stage"] is stage and pbd.kwargs["path"] == material

    # The fallback must use the configured asset mount, independent of cwd.
    default_mdl = str(tmp_path / "Assets" / "Material" / "Fluid" / "Linen_Blue.mdl")
    monkeypatch.setitem(sys.modules, "env.global_configs", SimpleNamespace(ASSETS_PATH=str(tmp_path / "Assets")))
    actor.instance_config = {"visual": {}}
    shader.GetSourceAsset.return_value = SimpleNamespace(path=default_mdl, resolvedPath="")
    scene_utils.create_mdl_material.reset_mock()
    fluid.FluidObject._apply_material(actor)
    scene_utils.create_mdl_material.assert_called_once_with(default_mdl, "Linen_Blue", material)
