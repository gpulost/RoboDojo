"""A sparse layout inventory must still read the corresponding support recording."""
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys


def test_sparse_layout_selects_matching_trajectory_file(tmp_path):
    task = "imitate_sorting_sequence"
    layouts = []
    recordings = []
    for file_id in (0, 19):
        layout = tmp_path / "Assets/Eval_Layout/RoboDojo/arx_x5/0" / f"{task}_{file_id}.json"
        recording = tmp_path / "Assets/Traj/RoboDojo" / task / "0" / f"{file_id}.pkl"
        data = {"joint_path": [], "target_label": [f"target_{file_id}"] * 5,
                "aim_label": ["aim"] * 5, "target_place_tag": ["basket"] * 5}
        objects = {"Rigid": {"box": [{"label": f"target_{file_id}", "category_idx": 0,
                                     "default_pos": [0., 0., 0.7], "default_ori": [1., 0., 0., 0.]}]}}
        for manifest, path, raw in ((layouts, layout, json.dumps(objects).encode()),
                                    (recordings, recording, pickle.dumps(data))):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            manifest.append({"path": str(path.relative_to(tmp_path)), "size": len(raw),
                             "sha256": hashlib.sha256(raw).hexdigest()})
    layout_manifest = tmp_path / "layouts.json"
    trajectory_manifest = tmp_path / "recordings.json"
    layout_manifest.write_text(json.dumps(layouts))
    trajectory_manifest.write_text(json.dumps({"revision": "fixture", "files": recordings}))
    command = [sys.executable, str(Path(__file__).with_name("audit_task_lanes.py")), "--assets-root", str(tmp_path),
               "--tasks", task, "--layout-ids", "0", "19", "--layout-manifest", str(layout_manifest),
               "--trajectory-manifest", str(trajectory_manifest)]
    result = json.loads(subprocess.check_output(command, text=True))
    assert result["fixture_support_recordings"] == []
    assert result["real_support_recordings"] == sorted(row["path"] for row in recordings)
