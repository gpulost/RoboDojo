"""Optional private recording of effective PhysX cooking-cache settings."""
import json
import os
import time


def record_physx_cache_settings():
    directory = os.environ.get('ROBODOJO_PHYSX_CACHE_AUDIT_DIR')
    if not directory:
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
        record = {'pid':os.getpid(), 'monotonic_ns':time.monotonic_ns(),
                  'settings':{key:settings.get(key) for key in keys}}
        with open(os.path.join(directory,f'physx-cache-{os.getpid()}.jsonl'),'a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,separators=(',',':'))+'\n')
    except (ImportError, OSError, TypeError, ValueError, AttributeError):
        # Missing evidence is a failed experiment, never a failed rollout.
        pass
