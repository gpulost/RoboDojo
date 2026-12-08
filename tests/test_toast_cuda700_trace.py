import json
from types import SimpleNamespace

from robodojo_runtime.toast_cuda700_trace import record


def test_only_failure_chunk_is_traced_with_actor_inventory(tmp_path, monkeypatch):
    path = tmp_path/'frame.jsonl'
    monkeypatch.setenv('ROBODOJO_TOAST_FRAME_TRACE', str(path))
    env = SimpleNamespace(take_action_cnt=[300], sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=123)),
        scene_manager=SimpleNamespace(_rigid_and_dynamic_objects=[{'bread': object()}],
                                      _articulation_objects=[{'toaster': object()}]))
    record(env, 'frame_before')
    assert not path.exists()
    env.take_action_cnt=[301]
    record(env, 'frame_before')
    record(env, 'physics_before')
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]['active_rigid'][0]['name']=='bread' and rows[0]['active_articulation'][0]['name']=='toaster'
    assert [r['event'] for r in rows]==['frame_before','physics_before']
    assert all(r['action_count']==301 and r['physics_tick']==123 for r in rows)
