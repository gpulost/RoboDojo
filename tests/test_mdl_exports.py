from unittest.mock import Mock

import pytest

from robodojo_runtime import mdl_exports


def test_existing_multi_export_keeps_requested_name_without_kit(tmp_path, monkeypatch):
    module = tmp_path / "Wood.mdl"
    module.write_text('/* export material Bogus() */ export /* label */ material Wood(int a=0) = material();\n'
                      'export material Matte() = Wood(3);')
    lookup = Mock(side_effect=AssertionError("unexpected Kit lookup"))
    monkeypatch.setattr(mdl_exports, "_kit_exports", lookup)
    resolver = mdl_exports.MdlExportResolver(tmp_path)
    assert resolver.resolve(module, "Wood") == "Wood"
    assert resolver.resolve(module, "Matte") == "Matte"
    assert not lookup.called


def test_missing_subidentifier_passes_through_by_default_and_strict_mode_lists_candidates(tmp_path, monkeypatch, caplog):
    module = tmp_path / "Wood.mdl"
    module.write_text('// export material Wood()\nstring example = "export material Wood()";')
    monkeypatch.setattr(mdl_exports, "_kit_exports", lambda _: {"Template": True, "Glossy": False, "Red": False})
    with caplog.at_level("WARNING"):
        assert mdl_exports.MdlExportResolver(tmp_path).resolve(module, "Wood") == "Wood"
    assert "passing through requested name" in caplog.text
    with pytest.raises(ValueError, match="authored visual preset is unspecified") as err:
        mdl_exports.MdlExportResolver(tmp_path, strict=True).resolve(module, "Wood")
    assert "['Glossy', 'Red']" in str(err.value) and "Template" not in str(err.value)


def test_logical_module_identity_and_per_world_cache(tmp_path, monkeypatch, caplog):
    original = tmp_path / "source.mdl"
    original.write_text("export material Source() = material();")
    for name in ("One", "Two"):
        link = tmp_path / "Assets" / name / "Wood.mdl"
        link.parent.mkdir(parents=True)
        link.symlink_to(original)
    calls = Mock(return_value={"Shiny": False, "Dull": False, "Complex Ω": False})
    monkeypatch.setattr(mdl_exports, "_kit_exports", calls)
    first = mdl_exports.MdlExportResolver(tmp_path, {"Assets/One/Wood.mdl": "Complex Ω",
                                                     "Assets/Two/Wood.mdl": "Dull"})
    second = mdl_exports.MdlExportResolver(tmp_path, {"Assets/One/Wood.mdl": "Shiny"})
    with caplog.at_level("INFO"):
        assert first.resolve(tmp_path / "Assets/One/Wood.mdl", "Wood") == "Complex Ω"
        assert first.resolve("Assets/One/Wood.mdl", "Wood") == "Complex Ω"
        assert first.resolve("Assets/Two/Wood.mdl", "Wood") == "Dull"
        assert second.resolve("Assets/One/Wood.mdl", "Wood") == "Shiny"
    assert calls.call_count == 3 and "sha256=" in caplog.text


@pytest.mark.parametrize("overrides", [[], {"file.mdl": ""}, {"no.ext": "Mat"},
                                        {"./file.mdl": "A", "file.mdl": "B"}])
def test_invalid_configuration(tmp_path, overrides):
    with pytest.raises((ValueError, TypeError)):
        mdl_exports.MdlExportResolver(tmp_path, overrides)


def test_reject_invalid_explicit_export_even_if_module_stem_exists(tmp_path, monkeypatch):
    path = tmp_path / "Wood.mdl"
    path.write_text("export material Wood() = material();")
    monkeypatch.setattr(mdl_exports, "_kit_exports", lambda _: {"Wood": False})
    with pytest.raises(ValueError, match="configured override is not exported"):
        mdl_exports.MdlExportResolver(tmp_path, {str(path): "Typo"}).resolve(path, "Wood")
