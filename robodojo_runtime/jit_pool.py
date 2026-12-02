"""Planning for the opt-in experimental bounded per-lane actor pool."""


def plan_pool(pool_keys, requested_keys, capacity):
    """Return least-recently-inserted evictions and missing keys, without mutation.

    Requested objects are never evicted. The caller must fail closed if a
    physical stage mutation or collision-filter update fails.
    """
    pool_keys, requested_keys = tuple(pool_keys), tuple(requested_keys)
    if type(capacity) is not int or capacity < 1:
        raise ValueError("pool capacity must be a positive integer")
    if len(set(pool_keys)) != len(pool_keys) or len(set(requested_keys)) != len(requested_keys):
        raise ValueError("pool and requested object identities must be distinct")
    if len(requested_keys) > capacity:
        raise ValueError("requested layout exceeds the per-lane pool capacity")
    pool_set, requested_set = set(pool_keys), set(requested_keys)
    missing = tuple(key for key in requested_keys if key not in pool_set)
    need = max(0, len(pool_keys) + len(missing) - capacity)
    evictable = [key for key in pool_keys if key not in requested_set]
    if len(evictable) < need:
        raise ValueError("cannot satisfy pool capacity without evicting requested objects")
    return tuple(evictable[:need]), missing
