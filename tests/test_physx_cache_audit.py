import json
import os
import tempfile
import types
from pathlib import Path
from unittest.mock import patch
from robodojo_runtime.physx_cache_audit import record_physx_cache_settings


def test_opt_in_settings_record_and_missing_directory_is_passive():
    settings=types.SimpleNamespace(get=lambda key: {'/persistent/physics/useLocalMeshCache':True}.get(key))
    carb=types.SimpleNamespace(settings=types.SimpleNamespace(get_settings=lambda:settings))
    with tempfile.TemporaryDirectory() as d, patch.dict('sys.modules',{'carb':carb}):
        with patch.dict(os.environ,{'ROBODOJO_PHYSX_CACHE_AUDIT_DIR':d}):
            record_physx_cache_settings()
            row=json.loads(list(Path(d).glob('physx-cache-*.jsonl'))[0].read_text())
            assert row['settings']['/persistent/physics/useLocalMeshCache'] is True
            os.environ['ROBODOJO_PHYSX_CACHE_AUDIT_DIR']=str(Path(d)/'missing')
            record_physx_cache_settings()


def test_explicit_cache_is_validated(tmp_path,monkeypatch):
    import pytest
    values={'/UJITSO/datastore/localCachePath':str(tmp_path),
            '/persistent/physics/useLocalMeshCache':True,
            '/physics/cooking/ujitsoCollisionCooking':True}
    settings=types.SimpleNamespace(get=lambda key:values.get(key))
    carb=types.SimpleNamespace(settings=types.SimpleNamespace(get_settings=lambda:settings))
    monkeypatch.setitem(__import__('sys').modules,'carb',carb)
    monkeypatch.setenv('ROBODOJO_EXPECT_UJITSO_CACHE_DIR',str(tmp_path))
    monkeypatch.delenv('ROBODOJO_PHYSX_CACHE_AUDIT_DIR',raising=False)
    record_physx_cache_settings()
    values['/physics/cooking/ujitsoCollisionCooking']=False
    with pytest.raises(RuntimeError):record_physx_cache_settings()
