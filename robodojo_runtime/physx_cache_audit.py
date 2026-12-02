"""Optional private recording and validation of PhysX cache settings."""
import json
import os
from pathlib import Path
import time


def record_physx_cache_settings():
    directory = os.environ.get('ROBODOJO_PHYSX_CACHE_AUDIT_DIR')
    expected = os.environ.get('ROBODOJO_EXPECT_UJITSO_CACHE_DIR')
    if not directory and not expected:
        return
    try:
        import carb
        settings = carb.settings.get_settings()
        keys = (
            '/UJITSO/datastore/localCachePath',
            '/persistent/physics/useLocalMeshCache',
            '/persistent/physics/localMeshCacheSizeMB',
            '/physics/cooking/ujitsoCollisionCooking',
            '/persistent/physics/cooking/ujitsoCookingMaxProcessCount',
        )
        values = {key:settings.get(key) for key in keys}
        if expected:
            actual = values['/UJITSO/datastore/localCachePath']
            if (not actual or Path(actual).resolve() != Path(expected).resolve()
                    or values['/persistent/physics/useLocalMeshCache'] is not True
                    or values['/physics/cooking/ujitsoCollisionCooking'] is not True):
                raise RuntimeError('PhysX cache settings do not match the requested directory and flags')
        if directory:
            record = {'pid':os.getpid(), 'monotonic_ns':time.monotonic_ns(),'settings':values}
            with open(os.path.join(directory,f'physx-cache-{os.getpid()}.jsonl'),'a',encoding='utf-8') as stream:
                stream.write(json.dumps(record,separators=(',',':'))+'\n')
    except (ImportError, OSError, TypeError, ValueError, AttributeError):
        if expected:
            raise
        # Optional diagnostics must not change baseline behavior.
