import numpy as np
import pytest
import hashlib
import json

from robodojo_runtime.settled_cloth import SnapshotCache, assets_fingerprint, identity, to_lane_state, to_mesh_state


def test_positions_and_velocities_move_between_lane_frames_without_mutation():
    points = np.array([[1., 2., 3.], [-3., 4., 1.]])
    velocities = np.array([[0.2, -0.3, 0.4], [0.5, 0.6, -0.7]])
    frame = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.], [4., 3., 2., 1.]])
    origin = np.array([4., 0., 0.])
    state = to_lane_state(points, velocities, frame, origin)
    target = frame.copy()
    target[3, :3] += np.array([0., 8., 0.])
    restored = to_mesh_state(state, target, origin + [0., 8., 0.])
    np.testing.assert_allclose(restored['positions'], points, atol=1e-6)
    np.testing.assert_allclose(restored['velocities'], velocities, atol=1e-6)
    np.testing.assert_allclose(points[0], [1., 2., 3.])


def test_identity_binds_task_layout_seed_asset_and_config():
    base = ('fold_clothes', {'Garment': {'x': 1}}, 5, 'a' * 64, {'physics': 'cpu'})
    expected = identity(*base)
    for item in [
        ('fold_clothes_random', *base[1:]),
        (base[0], {'Garment': {'x': 2}}, *base[2:]),
        (*base[:2], 6, *base[3:]),
        (*base[:3], 'b' * 64, base[4]),
        (*base[:4], {'physics': 'gpu'}),
    ]:
        assert identity(*item) != expected


def test_rejects_invalid_snapshot_and_cache_is_bounded_and_copies():
    with pytest.raises(ValueError):
        to_lane_state([[1., 2., 3.]], [[float('nan'), 0., 0.]], np.eye(4), [0., 0., 0.])
    with pytest.raises(ValueError):
        to_mesh_state({'positions': [[1., 2., 3.]], 'velocities': [[0., 0., 0.]]}, np.zeros((4, 4)), [0., 0., 0.])
    cache = SnapshotCache(1)
    key1, key2 = 'a' * 64, 'b' * 64
    cache.put(key1, {'points': np.array([1.])})
    got = cache.get(key1)
    got['points'][0] = 5
    assert cache.get(key1)['points'][0] == 1
    cache.put(key2, {'points': np.array([2.])})
    assert cache.get(key1) is None


def test_asset_fingerprint_rejects_changed_or_unlisted_files(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    asset = root / "garment.usdz"
    asset.write_bytes(b"garment")
    manifest = tmp_path / "assets.json"
    manifest.write_text(json.dumps({"garment.usdz": hashlib.sha256(asset.read_bytes()).hexdigest()}))
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    result = assets_fingerprint(root, manifest, manifest_sha, [asset])
    assert len(result) == 64
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from manifest"):
        assets_fingerprint(root, manifest, manifest_sha, [asset])


def test_native_candidate_configuration_preserves_condition_and_removes_shared_mode():
    from robodojo_runtime.settled_cloth import native_candidate_config
    source = {'task_name': 'fold_clothes_random', 'random': True, 'shared_world': True,
              'shared_world_reset_mode': 'reset_dr_fast', 'rigid_mass_profiles': {'asset': 'explicit'}}
    result = native_candidate_config(source)
    assert result == {'task_name': 'fold_clothes_random', 'random': False, 'shared_world': False,
                      'rigid_mass_profiles': {'asset': 'explicit'}}
    result['rigid_mass_profiles']['asset'] = 'modified'
    assert source['rigid_mass_profiles']['asset'] == 'explicit'


def test_candidate_rigid_remap_uses_semantic_identity_and_rejects_mismatch():
    from types import SimpleNamespace
    from robodojo_runtime.shared_world import _remap_candidate_state
    record = {'category_idx': 1, 'inst_name': 'pooled-91', 'type': 'cluttered'}
    obj = SimpleNamespace(model_name='card')
    scene = SimpleNamespace(layout_manager=SimpleNamespace(get_layout_records=lambda *_: [record]),
                            _rigid_and_dynamic_objects=[{'pooled-91': obj}])
    env = SimpleNamespace(scene_manager=scene)
    native_key = (None, 'Clutter', 'card', 1)
    state = ({native_key: ('pose', 'rotation', 'velocity', 'angular')}, ['robot'], ['camera'])
    bodies, robots, cameras = _remap_candidate_state(env, 0, state)
    assert bodies == {'pooled-91': state[0][native_key]}
    assert robots == ['robot'] and cameras == ['camera']
    with pytest.raises(ValueError, match='inventories differ'):
        _remap_candidate_state(env, 0, ({}, [], []))


def test_warm_reset_uses_matching_cached_candidate_and_keeps_peer_rng(monkeypatch):
    import random
    from types import SimpleNamespace
    from robodojo_runtime import shared_world
    from robodojo_runtime.settled_cloth import SnapshotCache
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), seed_manager=SimpleNamespace(
        seed_info=list(range(4)), get_seed_scene_info=lambda i: {'layout': i}))
    world._closed = False
    world._usable = True
    world._initialized = [True, True]
    world._terminated = [False, False]
    world._truncated = [False, False]
    world._last_obs = [None, None]
    world._episode_metadata = [None, {'layout_id': 1, 'sim_seed': 1}]
    world._layout_rngs = [random.Random(1), random.Random(2)]
    world._fixtures = world._gpu = None
    world.random = False
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    world.task_config = {'task_name': 'fold_clothes', 'shared_world_reset_mode': 'reset_dr_fast',
                         'shared_world_settled_cloth': True}
    world._settled_cloth_cache = SnapshotCache()
    peer_rng = world._layout_rngs[1].getstate()
    key = 'a' * 64
    monkeypatch.setattr(shared_world, '_settled_cloth_key', lambda *_: key)
    attempts, applied = [], []
    candidate = (({}, [], []), 'instruction', {'positions': [[1, 2, 3]], 'velocities': [[0, 0, 0]]}, key)
    monkeypatch.setattr(shared_world, '_prepare_candidate', lambda *args, **kwargs: attempts.append(args) or [candidate])
    world._apply_reset = lambda lanes, layouts, seeds, states, **kwargs: applied.append((lanes, kwargs['cloth_candidates']))
    world.reset([0], [0])
    world.reset([0], [0])
    assert len(attempts) == 1 and len(applied) == 2
    assert all(lanes == [0] and candidates[0][3] == key for lanes, candidates in applied)
    assert world._layout_rngs[1].getstate() == peer_rng
    assert world._episode_metadata[1] == {'layout_id': 1, 'sim_seed': 1}


def test_candidate_identity_mismatch_fails_before_resident_reset(monkeypatch):
    import random
    from types import SimpleNamespace
    from robodojo_runtime import shared_world
    from robodojo_runtime.settled_cloth import SnapshotCache
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), seed_manager=SimpleNamespace(get_seed_scene_info=lambda i: {'layout': i}))
    world._closed = False
    world._usable = True
    world._initialized = [True]
    world._layout_rngs = [random.Random(1)]
    world._fixtures = world._gpu = None
    world.random = False
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    world.task_config = {'task_name': 'fold_clothes', 'shared_world_reset_mode': 'reset_dr_fast',
                         'shared_world_settled_cloth': True}
    world._settled_cloth_cache = SnapshotCache()
    called = []
    world._apply_reset = lambda *args, **kwargs: called.append(True)
    monkeypatch.setattr(shared_world, '_settled_cloth_key', lambda *_: 'a' * 64)
    monkeypatch.setattr(shared_world, '_prepare_candidate', lambda *args, **kwargs: [({}, '', {}, 'b' * 64)])
    with pytest.raises(RuntimeError, match='identity differs'):
        world.reset([0], [0])
    assert not called and world._usable


def test_candidate_worker_exports_native_state_after_first_observation(monkeypatch):
    from types import SimpleNamespace
    from robodojo_runtime import arena_exec_audit, shared_world
    calls = []
    env = SimpleNamespace(obs_manager=SimpleNamespace(instruction=['fold']), scene_manager=object())
    class FakeNative:
        def __init__(self, config, *, n_envs, fast_shutdown, gpu, **extra):
            calls.append(('create', config, n_envs, extra))
            self.env = env
        def get_native_obs(self):
            calls.append(('get_native_obs',))
        def close(self, clear_cache):
            calls.append(('close', clear_cache))
    class Connection:
        def send(self, result):
            calls.append(('send', result))
        def close(self):
            calls.append(('connection_close',))
    monkeypatch.setattr(arena_exec_audit, 'verify_exec_allocator', lambda role: None)
    monkeypatch.setattr(shared_world, 'NativeEnv', FakeNative)
    monkeypatch.setattr(shared_world, '_reset_validated', lambda *args: calls.append(('reset',)))
    monkeypatch.setattr(shared_world, '_export_state', lambda *args: ('rigid', 'robot', 'camera'))
    monkeypatch.setattr(shared_world, '_capture_settled_cloth', lambda *args: {'positions': [1], 'velocities': [2]})
    monkeypatch.setattr(shared_world, '_settled_cloth_key', lambda *args: 'a' * 64)
    config = {'task_name': 'fold_clothes', 'shared_world': True, 'shared_world_settled_cloth': True,
              'shared_world_reset_mode': 'reset_dr_fast', 'rigid_mass_profiles': {'condition': 'kept'}}
    shared_world._candidate_worker(Connection(), config, [{'Garment': {}}], [0], None)
    create = next(entry for entry in calls if entry[0] == 'create')
    assert create[1]['shared_world'] is False and 'shared_world_reset_mode' not in create[1]
    assert create[1]['rigid_mass_profiles'] == {'condition': 'kept'} and create[2] == 1
    assert calls.index(('reset',)) < calls.index(('get_native_obs',)) < next(i for i, x in enumerate(calls) if x[0] == 'send')
    result = next(entry[1] for entry in calls if entry[0] == 'send')
    assert result[0] == 'ok' and result[1][0][3] == 'a' * 64


@pytest.mark.parametrize('task', ['fold_clothes', 'fold_clothes_random'])
def test_fold_direct_reset_defaults_to_settled_cloth_and_rejects_explicit_false(monkeypatch, task):
    from robodojo_runtime import shared_world
    with pytest.raises(ValueError, match='native settled-cloth candidate'):
        shared_world.SharedWorld(
            {'task_name': task, 'shared_world_reset_mode': 'reset_dr_fast', 'shared_world_settled_cloth': False}, 2
        )
    class NativeInitializationReached(Exception):
        pass
    monkeypatch.setattr(shared_world.NativeEnv, '__init__', lambda *a, **kw: (_ for _ in ()).throw(NativeInitializationReached()))
    with pytest.raises(NativeInitializationReached):
        shared_world.SharedWorld({'task_name': task, 'shared_world_reset_mode': 'reset_dr_fast'}, 2)


@pytest.mark.parametrize('diagnostic', [None, 1, 'true'])
def test_settled_cloth_diagnostic_flag_rejects_non_boolean(diagnostic):
    from robodojo_runtime.shared_world import SharedWorld
    config = {'task_name': 'fold_clothes', 'shared_world_reset_mode': 'reset_dr_fast',
              'shared_world_settled_cloth': True, 'shared_world_cloth_diagnostic_mode': diagnostic}
    with pytest.raises(ValueError, match='must be boolean'):
        SharedWorld(config, 2)


@pytest.mark.parametrize('task', ['fold_clothes', 'fold_clothes_random'])
def test_explicit_diagnostic_opt_in_reaches_native_initialization(monkeypatch, task):
    from robodojo_runtime import shared_world
    class NativeInitializationReached(Exception):
        pass
    def stop_before_launch(*args, **kwargs):
        raise NativeInitializationReached
    monkeypatch.setattr(shared_world.NativeEnv, '__init__', stop_before_launch)
    config = {'task_name': task, 'shared_world_reset_mode': 'reset_dr_fast',
              'shared_world_settled_cloth': True, 'shared_world_cloth_diagnostic_mode': True}
    with pytest.raises(NativeInitializationReached):
        shared_world.SharedWorld(config, 2)


def test_topology_marks_settled_cloth_as_verified():
    from types import SimpleNamespace
    from robodojo_runtime.shared_world import SharedWorld
    world = object.__new__(SharedWorld)
    world.task_config = {'task_name': 'fold_clothes', 'shared_world_reset_mode': 'reset_dr_fast'}
    world.env = SimpleNamespace(num_envs=2, step_lim=200)
    info, = world.world_topology()
    assert info['settled_cloth'] == 'native_candidate_verified'


def test_pause_parked_articulation_gravity_defaults_on_for_reset_dr_fast():
    from robodojo_runtime.shared_world import _pause_parked_articulation_gravity_enabled
    assert _pause_parked_articulation_gravity_enabled({'shared_world_reset_mode': 'reset_dr_fast'}) is True
    assert _pause_parked_articulation_gravity_enabled(
        {'shared_world_reset_mode': 'reset_dr_fast', 'shared_world_pause_parked_articulation_gravity': False}
    ) is False
    assert _pause_parked_articulation_gravity_enabled({'shared_world_reset_mode': 'candidate'}) is False


def test_random_cloth_retries_only_unstable_lane_and_keeps_one_deadline(monkeypatch):
    import random
    from types import SimpleNamespace
    from robodojo_runtime import shared_world
    from robodojo_runtime.settled_cloth import SnapshotCache
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), seed_manager=SimpleNamespace(
        seed_info=list(range(4)), get_seed_scene_info=lambda i: {'layout': i}))
    world._closed = False
    world._usable = True
    world._initialized = [True, True]
    world._terminated = [False, False]
    world._truncated = [False, False]
    world._last_obs = [None, None]
    world._episode_metadata = [None, None]
    world._layout_rngs = [random.Random(1), random.Random(2)]
    world._fixtures = world._gpu = None
    world.random = True
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    world.task_config = {'task_name': 'fold_clothes_random', 'shared_world_reset_mode': 'reset_dr_fast',
                         'shared_world_settled_cloth': True}
    world._settled_cloth_cache = SnapshotCache()
    key = lambda env, config, layout, seed: hashlib.sha256(f"{layout['layout']}:{seed}".encode()).hexdigest()
    monkeypatch.setattr(shared_world, '_settled_cloth_key', key)
    calls = []
    def candidate(config, layouts, seeds, gpu, *, deadline):
        calls.append((layouts[0], seeds[0], deadline))
        if len(calls) == 2:
            raise shared_world._CandidateUnstable([0], 'unstable')
        return [(({}, [], []), 'fold', {'positions': [], 'velocities': []}, key(None, None, layouts[0], seeds[0]))]
    monkeypatch.setattr(shared_world, '_prepare_candidate', candidate)
    world._apply_reset = lambda *args, **kwargs: None
    world.reset([0, 1], [0, 1])
    assert len(calls) == 3 and len({entry[2] for entry in calls}) == 1
    assert calls[1][:2] != calls[2][:2]
    assert world._episode_metadata[0]['layout_id'] == calls[0][0]['layout']
    assert world._episode_metadata[1]['layout_id'] == calls[2][0]['layout']


def test_cloth_candidate_cleanup_failure_invalidates_world(monkeypatch):
    import random
    from types import SimpleNamespace
    from robodojo_runtime import shared_world
    from robodojo_runtime.settled_cloth import SnapshotCache
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), seed_manager=SimpleNamespace(get_seed_scene_info=lambda i: {'layout': i}))
    world._closed = False
    world._usable = True
    world._initialized = [True]
    world._layout_rngs = [random.Random(1)]
    world._fixtures = world._gpu = None
    world.random = False
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    world.task_config = {'task_name': 'fold_clothes', 'shared_world_reset_mode': 'reset_dr_fast',
                         'shared_world_settled_cloth': True}
    world._settled_cloth_cache = SnapshotCache()
    monkeypatch.setattr(shared_world, '_settled_cloth_key', lambda *_: 'a' * 64)
    def fail(*args, **kwargs):
        raise shared_world._CandidateCleanupError('candidate cleanup failed')
    monkeypatch.setattr(shared_world, '_prepare_candidate', fail)
    with pytest.raises(shared_world._CandidateCleanupError):
        world.reset([0], [0])
    assert not world._usable


def test_validate_lane_pose_normalizes_and_rejects_bad_inputs():
    from robodojo_runtime.settled_cloth import validate_lane_pose
    pos, ori = validate_lane_pose([0.026, -0.14, 0.784], [2.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(pos, [0.026, -0.14, 0.784], atol=1e-6)
    np.testing.assert_allclose(ori, [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    with pytest.raises(ValueError, match='finite 3D position'):
        validate_lane_pose([0.0, float('nan'), 0.0], [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='degenerate'):
        validate_lane_pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])


def test_compute_smooth_normals_supports_interpolations_orientation_and_polygons():
    from robodojo_runtime.settled_cloth import compute_smooth_normals
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    tri_counts = np.array([3, 3], dtype=np.int32)
    tri_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)

    fv = compute_smooth_normals(points, tri_counts, tri_indices, interpolation='faceVarying')
    assert fv.shape == (6, 3) and fv.dtype == np.float32
    np.testing.assert_allclose(fv, np.tile([0.0, 0.0, 1.0], (6, 1)), atol=1e-6)

    vx = compute_smooth_normals(points, tri_counts, tri_indices, interpolation='vertex', orientation='leftHanded')
    assert vx.shape == (4, 3)
    np.testing.assert_allclose(vx, np.tile([0.0, 0.0, -1.0], (4, 1)), atol=1e-6)

    uni = compute_smooth_normals(points, [4], [0, 1, 2, 3], interpolation='uniform')
    assert uni.shape == (1, 3)
    np.testing.assert_allclose(uni, [[0.0, 0.0, 1.0]], atol=1e-6)

    with pytest.raises(ValueError, match='interpolation'):
        compute_smooth_normals(points, tri_counts, tri_indices, interpolation='invalid')
    with pytest.raises(ValueError, match='out-of-range'):
        compute_smooth_normals(points, [3], [0, 1, 9], interpolation='vertex')


def test_snapshot_config_identity_ignores_runtime_paths_and_binds_physics():
    from robodojo_runtime.settled_cloth import snapshot_config_identity
    a = {
        'task_name': 'fold_clothes', 'env_cfg_type': 'arx_x5', 'action_dims': [6, 6, 1, 1],
        'save_dir': '/tmp/run_a', 'cuda_device': 0, 'eval_seed': 1, 'layout_rng_seed': 42,
        'headless': True, 'max_episode_steps': 10, 'shared_world': True,
        'shared_world_lanes_per_world': 2, 'shared_world_cloth_cache_dir': '/tmp/cache_a',
        'rigid_mass_profiles': {'box': 1.0},
    }
    b = {
        'task_name': 'fold_clothes', 'env_cfg_type': 'arx_x5', 'action_dims': [6, 6, 1, 1],
        'save_dir': '/tmp/run_b', 'cuda_device': 3, 'eval_seed': 99, 'layout_rng_seed': 7,
        'headless': False, 'max_episode_steps': 500, 'shared_world': False,
        'shared_world_lanes_per_world': 8, 'shared_world_cloth_cache_dir': '/tmp/cache_b',
        'rigid_mass_profiles': {'box': 1.0},
    }
    assert snapshot_config_identity(a) == snapshot_config_identity(b)
    b['rigid_mass_profiles']['box'] = 2.0
    assert snapshot_config_identity(a) != snapshot_config_identity(b)


def test_disk_backed_snapshot_cache_roundtrip_and_tamper_detection(tmp_path):
    cache_dir = tmp_path / 'settled-cache'
    key = 'c' * 64
    state = (
        {(None, 'Clutter', 'card', 1): (
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
        )},
        [(np.arange(13, dtype=np.float32), np.zeros(7, dtype=np.float32))],
        [(np.array([0.0, 0.0, 1.0], dtype=np.float32), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))],
    )
    cloth = {
        'positions': np.array([[0.0, 0.0, 0.8], [0.1, 0.0, 0.8]], dtype=np.float64),
        'velocities': np.zeros((2, 3), dtype=np.float64),
        'lane_pose_pos': [0.02, -0.14, 0.78],
        'lane_pose_ori': [1.0, 0.0, 0.0, 0.0],
        'garment_asset_sha256': 'd' * 64,
    }
    candidate = (state, 'fold the shirt', cloth, key)

    writer = SnapshotCache(limit=4, cache_dir=cache_dir)
    assert writer.get(key) is None
    assert writer.stats['misses'] == 1
    writer.put(key, candidate)
    assert writer.stats['writes_disk'] == 1

    reader = SnapshotCache(limit=4, cache_dir=cache_dir)
    loaded = reader.get(key)
    assert loaded is not None and reader.stats['hits_disk'] == 1
    assert loaded[1] == 'fold the shirt' and loaded[3] == key
    assert list(loaded[0][0].keys()) == [(None, 'Clutter', 'card', 1)]
    np.testing.assert_array_equal(loaded[2]['positions'], cloth['positions'])
    assert loaded[2]['lane_pose_pos'] == cloth['lane_pose_pos']
    # Second read hits in-memory LRU
    assert reader.get(key) is not None and reader.stats['hits_memory'] == 1

    # Tampering with NPZ fails closed
    npz_path = cache_dir / key[:2] / f'{key}.npz'
    npz_path.write_bytes(npz_path.read_bytes() + b'corrupt')
    reader2 = SnapshotCache(limit=4, cache_dir=cache_dir)
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        reader2.get(key)


def test_assets_fingerprint_direct_hashes_selected_files_and_detects_changes(tmp_path):
    from robodojo_runtime.settled_cloth import assets_fingerprint_direct
    root = tmp_path / 'assets'
    root.mkdir()
    garment = root / 'shirt.usdz'
    garment.write_bytes(b'cloth-v1')
    fp1 = assets_fingerprint_direct(root, [garment])
    assert len(fp1) == 64
    garment.write_bytes(b'cloth-v2')
    fp2 = assets_fingerprint_direct(root, [garment])
    assert fp2 != fp1
    outside = tmp_path / 'outside.usdz'
    outside.write_bytes(b'escape')
    with pytest.raises(ValueError, match='escapes'):
        assets_fingerprint_direct(root, [outside])


def test_layout_keyed_cloth_cache_reuses_snapshot_across_different_sim_seeds(monkeypatch):
    import random
    from types import SimpleNamespace
    from robodojo_runtime import shared_world
    from robodojo_runtime.settled_cloth import SnapshotCache

    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), seed_manager=SimpleNamespace(
        seed_info=[0, 1], get_seed_scene_info=lambda i: {'layout': i}))
    world._closed = False
    world._usable = True
    world._initialized = [True]
    world._terminated = [False]
    world._truncated = [False]
    world._last_obs = [None]
    world._episode_metadata = [None]
    world._layout_rngs = [random.Random(1)]
    world._fixtures = world._gpu = None
    world.random = False
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    world.task_config = {
        'task_name': 'fold_clothes',
        'shared_world_reset_mode': 'reset_dr_fast',
        'shared_world_settled_cloth': True,
        'shared_world_cloth_cache_by_layout': True,
    }
    world._settled_cloth_cache = SnapshotCache()
    seen_seeds = []
    def fake_key(env, cfg, layout, seed):
        seen_seeds.append(seed)
        return hashlib.sha256(f"{layout['layout']}:{seed}".encode()).hexdigest()
    monkeypatch.setattr(shared_world, '_settled_cloth_key', fake_key)
    cand_calls = []
    def fake_cand(cfg, layouts, seeds, gpu, *, deadline):
        cand_calls.append((layouts[0]['layout'], seeds[0]))
        k = fake_key(None, cfg, layouts[0], seeds[0])
        return [(({}, [], []), 'fold', {'positions': [], 'velocities': []}, k)]
    monkeypatch.setattr(shared_world, '_prepare_candidate', fake_cand)
    world._apply_reset = lambda *args, **kwargs: None
    world.reset([0], [0])
    world.reset([0], [0])
    assert cand_calls == [(0, 0)]
    assert all(s == 0 for s in seen_seeds)
