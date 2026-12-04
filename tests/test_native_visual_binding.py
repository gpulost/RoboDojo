"""Bind real USD surfaces with a minimal in-memory Kit command registry."""

import importlib.util
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest

from robodojo_runtime.mdl_material import bind_verified_material


@pytest.fixture
def visual_stage(monkeypatch):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdShade

    stage = Usd.Stage.CreateInMemory()
    isaac, omni = MagicMock(), MagicMock()
    isaac.core.prims.SingleGeometryPrim = isaac.core.prims.SingleClothPrim = object
    prims = isaac.core.utils.prims
    prims.get_prim_at_path.side_effect = stage.GetPrimAtPath
    prims.is_prim_path_valid.side_effect = lambda path: bool(stage.GetPrimAtPath(path))
    prims.get_prim_children.side_effect = lambda prim: prim.GetChildren()
    isaac.core.utils.string.find_unique_string_name.side_effect = lambda initial_name, **kwargs: initial_name
    isaac.core.utils.stage.add_reference_to_stage.side_effect = (
        lambda usd_path, prim_path: stage.DefinePrim(prim_path).GetReferences().AddReference(usd_path)
    )

    def preview(prim_path, **kwargs):
        if not stage.GetPrimAtPath(prim_path):
            UsdShade.Material.Define(stage, prim_path)
        return MagicMock()

    isaac.core.api.materials.preview_surface.PreviewSurface.side_effect = preview
    for name in ("isaacsim", "isaacsim.core", "isaacsim.core.api.materials.preview_surface",
                 "isaacsim.core.api.materials.particle_material", "isaacsim.core.api.materials.physics_material",
                 "isaacsim.core.prims", "isaacsim.core.simulation_manager", "isaacsim.core.utils",
                 "isaacsim.core.utils.prims", "isaacsim.core.utils.rotations", "isaacsim.core.utils.stage",
                 "isaacsim.core.utils.string", "omni", "omni.kit", "omni.kit.commands", "omni.usd",
                 "omni.usd.commands", "omni.usd.commands.usd_commands"):
        parent = isaac if name.startswith("isaacsim") else omni
        for component in name.split(".")[1:]:
            parent = getattr(parent, component)
        monkeypatch.setitem(sys.modules, name, parent)
    monkeypatch.setattr(pxr, "PhysxSchema", MagicMock(), raising=False)

    omni.usd.get_context.return_value.get_stage.return_value = stage
    commands = omni.kit.commands
    registry = {}
    command_module = omni.usd.commands.usd_commands
    for name in ("CreateMdlMaterialPrim", "BindMaterial", "CreatePrim"):
        setattr(command_module, name + "Command", type(name + "Command", (), {}))
    commands.get_command_class.side_effect = registry.get
    commands.register.side_effect = lambda cls: registry.update({cls.__name__.removesuffix("Command"): cls})

    def bind(command, *, prim_path, material_path, strength):
        assert registry["BindMaterial"].__name__ == command
        prim = stage.GetPrimAtPath(prim_path)
        mat = UsdShade.Material.Get(stage, material_path)
        return UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, strength), None

    commands.execute.side_effect = bind
    return stage, commands


@pytest.mark.parametrize("kind", ["garment", "geometry"])
@pytest.mark.parametrize("mode", ["color", "reference", "invalid_reference"])
def test_selected_material_resolves_on_mesh_and_children(visual_stage, tmp_path, kind, mode):
    from pxr import Usd, UsdGeom, UsdShade

    stage, commands = visual_stage
    mesh = UsdGeom.Mesh.Define(stage, "/Object/Mesh").GetPrim()
    child = UsdGeom.Mesh.Define(stage, "/Object/Mesh/Child").GetPrim()
    source = Path(__file__).parents[1] / f"robodojo_runtime/_source/env/scene_manager/objects/{kind}.py"
    spec = importlib.util.spec_from_file_location(f"native_{kind}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module.GarmentObject if kind == "garment" else module.GeometryObject
    actor = cls.__new__(cls)
    actor.prim, actor.usd_prim_path, actor.mesh_prim_path = mesh, "/Object", str(mesh.GetPath())
    actor.color_material_path = None

    if mode == "color":
        actor._apply_color_material([0.2, 0.4, 0.8])
        target = "/Object/Looks/color_material"
    else:
        src = Usd.Stage.CreateNew(str(tmp_path / "fabric.usda"))
        wrapper = src.DefinePrim("/Fabric", "Scope")
        src.SetDefaultPrim(wrapper)
        if mode == "reference":
            UsdShade.Material.Define(src, "/Fabric/Weave")
        src.GetRootLayer().Save()
        if mode == "invalid_reference":
            with pytest.raises(RuntimeError, match="no bindable material"):
                actor._apply_visual_material(src.GetRootLayer().identifier)
            return
        actor._apply_visual_material(src.GetRootLayer().identifier)
        target = actor.material_prim_path

    for prim in (mesh, child):
        resolved, rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        assert str(resolved.GetPath()) == str(target)
        assert UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(rel) == UsdShade.Tokens.strongerThanDescendants
    commands.execute.side_effect = lambda *args, **kwargs: (True, None)
    with pytest.raises(RuntimeError, match="binding mismatch"):
        bind_verified_material(mesh.GetPath(), "/Other", UsdShade.Tokens.strongerThanDescendants)
