"""Resolve authored MDL material names in the World that owns their USD stage."""

from collections.abc import Mapping
from hashlib import sha256
import logging
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)
# Only accept a literal declaration as the fast path. Ask Kit about other syntax,
# including escaped identifiers, compiled MDL, includes and newly authored files.
_TOKENS = re.compile(rb'//[^\r\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27|[A-Za-z_][A-Za-z_0-9]*|[^\s]', re.S)


def _declares(source, name):
    # Avoid lexing the common case when looking for a name absent from this file.
    if not name.isascii() or name.encode() not in source:
        return False
    goal = (b"export", b"material", name.encode(), b"(")
    matched = 0
    for match in _TOKENS.finditer(source):
        token = match.group()
        if token.startswith((b"//", b"/*")):
            continue
        if token == goal[matched]:
            matched += 1
            if matched == len(goal):
                return True
        else:
            matched = int(token == goal[0])
    return False


def _kit_exports(path):
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    if not manager.is_extension_enabled("omni.mdl.neuraylib"):
        manager.set_extension_enabled_immediate("omni.mdl.neuraylib", True)
    from omni.mdl import neuraylib, pymdlsdk as sdk

    ov = neuraylib.get_neuraylib()
    scope = neuraylib.create_temporary_db_scope(resolveResources=True)
    module_handle = None
    try:
        module_handle = ov.createMdlModule(str(path), scope)
        if not module_handle or not module_handle.valid():
            raise RuntimeError(f"Kit could not import MDL module {path}")
        transaction = sdk.attach_itransaction(ov.createReadingTransaction(scope))
        try:
            module = transaction.access_as(sdk.IModule, module_handle.dbName)
            if not module.is_valid_interface():
                raise RuntimeError(f"Kit could not read MDL exports for {path}")
            imported = urlsplit(str(module.get_filename()))
            if imported.scheme not in ("", "file") or imported.netloc not in ("", "localhost") or (
                Path(unquote(imported.path)).resolve() != path.resolve()
            ):
                raise RuntimeError(f"Kit loaded a different file while resolving MDL {path}")
            exports = {}
            for index in range(module.get_material_count()):
                definition = transaction.access_as(sdk.IFunction_definition, module.get_material(index))
                annotations = definition.get_annotations()
                hidden = bool(annotations and annotations.is_valid_interface() and any(
                    annotations.get_annotation(i).get_name() == "::anno::hidden()"
                    for i in range(annotations.get_size())
                ))
                exports[str(definition.get_mdl_simple_name())] = hidden
                annotations = definition = None
            module = None
            return exports
        finally:
            transaction.abort()
    finally:
        if module_handle and module_handle.valid():
            ov.destroyMdlModule(module_handle)
        neuraylib.destroy_temporary_db_scope(scope)


class MdlExportResolver:
    """Choose an export by exact file path and retain only the per-World decision."""

    def __init__(self, asset_root, overrides=None, *, strict=False):
        self.asset_root = Path(asset_root).absolute()
        self.strict = bool(strict)
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("mdl_export_overrides must map MDL file paths to export names")
        self._overrides = {}
        for key, value in overrides.items():
            if not isinstance(key, str) or not key or not isinstance(value, str) or not value:
                raise ValueError("mdl_export_overrides requires a nonempty file path and export name")
            path = self._key(key)
            if path.suffix.lower() != ".mdl":
                raise ValueError(f"MDL export override does not identify a .mdl file: {key}")
            if path in self._overrides:
                raise ValueError(f"Duplicate MDL export override for {key}")
            self._overrides[path] = value
        self._resolved = {}

    def _key(self, source):
        return Path(os.path.normpath(self.asset_root / source))

    def resolve(self, source, requested):
        path = self._key(source)
        key = path, requested
        if key in self._resolved:
            return self._resolved[key]
        override = self._overrides.get(path)
        data = path.read_bytes()
        if override is None and _declares(data, requested):
            selected = requested
        else:
            available = _kit_exports(path)
            selected = requested if override is None else override
            if selected not in available:
                visible = sorted(name for name, hidden in available.items() if not hidden)
                if override is None and not self.strict:
                    logger.warning(
                        "MDL %s has no export %r (visible=%s); passing through requested name to match official RoboDojo",
                        path, selected, visible,
                    )
                else:
                    reason = ("no override supplied; the authored visual preset is unspecified" if override is None
                              else "configured override is not exported")
                    raise ValueError(f"MDL {path} has no export {selected!r} ({reason}). "
                                     f"Visible exports: {visible}. Configure mdl_export_overrides for this file.")
            if override is not None:
                logger.info("MDL export override file=%s sha256=%s requested=%r selected=%r",
                            path, sha256(data).hexdigest(), requested, selected)
        self._resolved[key] = selected
        return selected
