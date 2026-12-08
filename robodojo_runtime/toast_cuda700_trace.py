"""Opt-in durable trace around the reproduced toast action failure boundary."""

import json
import os
import time


def record(env, event):
    path = os.environ.get('ROBODOJO_TOAST_FRAME_TRACE')
    if not path:
        return
    counts = getattr(env, 'take_action_cnt', None)
    if counts is None or len(counts) != 1 or not 301 <= int(counts[0]) <= 350:
        return
    row = dict(event=event, action_count=int(counts[0]), pid=os.getpid(), monotonic=time.monotonic(),
               physics_tick=int(env.sim.sim.current_time_step_index))
    if event == 'frame_before' and row['action_count'] == 301:
        scene = env.scene_manager
        def identities(registry):
            result=[]
            for name,obj in sorted(registry.items()):
                attrs=(getattr(obj, 'usd_prim_path', getattr(obj, 'prim_path', None)),
                       getattr(obj, 'model_name', None), getattr(obj, 'model_id', None))
                result.append(dict(name=name, **dict(zip(('prim_path','model_name','model_id'),
                    (None if value is None else str(value) for value in attrs)))))
            return result
        row['active_rigid'] = identities(scene._rigid_and_dynamic_objects[0])
        row['active_articulation'] = identities(scene._articulation_objects[0])
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')
        stream.flush()
