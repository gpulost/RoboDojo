"""Ensure Isaac Kit's USD material commands are present and verify their results."""

from pathlib import Path


def _ensure_usd_commands(commands, command_module):
    """Restore only missing USD commands; reject ambiguous or wrong registrations."""
    for name, cls in (
        ("CreateMdlMaterialPrim", command_module.CreateMdlMaterialPrimCommand),
        ("BindMaterial", command_module.BindMaterialCommand),
        ("CreatePrim", command_module.CreatePrimCommand),
    ):
        registered = commands.get_command_class(name)
        if registered is None:
            commands.register(cls)
            registered = commands.get_command_class(name)
        if registered is not cls:
            raise RuntimeError(f"Required USD command {name} is unavailable or ambiguous")


def _verify_mdl_identity(asset, name, mdl_path, mdl_name, material_path):
    asset_path = getattr(asset, "resolvedPath", "") or getattr(asset, "path", asset)
    if not isinstance(asset_path, str) or not asset_path or Path(asset_path).resolve() != Path(mdl_path).resolve() or name != mdl_name:
        raise RuntimeError(f"MDL shader identity mismatch at {material_path}: expected {mdl_path}::{mdl_name}")


def create_verified_mdl(mdl_path, mdl_name, material_path):
    """Create the requested MDL using Isaac's implementation and verify identity."""
    import omni.kit.commands as commands
    import omni.usd
    import omni.usd.commands.usd_commands as usd_commands
    from isaacsim.replicator.behavior.utils.scene_utils import create_mdl_material
    from pxr import UsdShade

    _ensure_usd_commands(commands, usd_commands)
    material = create_mdl_material(mdl_path, mdl_name, material_path)
    if not material or not material.GetPrim().IsValid() or str(material.GetPath()) != str(material_path):
        raise RuntimeError(f"MDL material was not created at {material_path}")
    shader_prim = omni.usd.get_shader_from_material(material.GetPrim(), get_prim=True)
    if shader_prim is None or not shader_prim.IsValid():
        raise RuntimeError(f"MDL shader missing at {material_path}")
    shader = UsdShade.Shader(shader_prim)
    asset = shader.GetSourceAsset("mdl")
    name = shader.GetSourceAssetSubIdentifier("mdl")
    if asset is None:
        # Isaac's opt-in legacy MDL schema stores equivalent values on the prim.
        module_attr = shader_prim.GetAttribute("module")
        name_attr = shader_prim.GetAttribute("name")
        asset = module_attr.Get() if module_attr else None
        name = name_attr.Get() if name_attr else None
    _verify_mdl_identity(asset, name, mdl_path, mdl_name, material_path)
    return material


def referenced_material_prim(root, source_path):
    """Return the material authored by a referenced USD wrapper or material root."""
    from pxr import UsdShade

    if root and root.IsA(UsdShade.Material):
        return root
    if root:
        for child in root.GetChildren():
            if child.IsA(UsdShade.Material):
                return child
    raise RuntimeError(f"Referenced USD has no bindable material: {source_path}")


def bind_verified_material(prim_path, material_path, strength=None):
    """Bind the requested material and fail if the resulting binding differs."""
    import omni.kit.commands as commands
    import omni.usd
    import omni.usd.commands.usd_commands as usd_commands
    from pxr import UsdShade

    _ensure_usd_commands(commands, usd_commands)
    options = {} if strength is None else {"strength": strength}
    ok, _ = commands.execute("BindMaterialCommand", prim_path=prim_path,
                             material_path=material_path, **options)
    if not ok:
        raise RuntimeError(f"Failed to bind material {material_path} to {prim_path}")
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
    bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not bound or str(bound.GetPath()) != str(material_path):
        raise RuntimeError(f"Material binding mismatch for {prim_path}: expected {material_path}")


# Existing fixture and fluid callers use the MDL-specific spelling.
bind_verified_mdl = bind_verified_material
