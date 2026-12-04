from types import SimpleNamespace

import torch

from robodojo_runtime.articulation_drives import read_drives, restore_drives


def test_restore_nonzero_articulation_commands_without_touching_the_peer():
    def lane(offset):
        view = SimpleNamespace()
        data = {}
        for i, field in enumerate(("position_targets", "velocity_targets", "actuation_forces")):
            value = torch.tensor([[i + 0.25, i - 0.5]]) + offset
            data[field] = value
            setattr(view, f"get_dof_{field}", lambda value=value: value)
            def write(target, indices, value=value):
                assert indices.tolist() == [0]
                value[indices.long()] = target
            setattr(view, f"set_dof_{field}", write)
        return view, data

    selected, commands = lane(0.)
    peer, peer_commands = lane(10.)
    initial = read_drives(selected)
    for value in commands.values():
        value.add_(4.)
    for value in peer_commands.values():
        value.sub_(2.)
    running_peer = read_drives(peer)
    restore_drives(selected, initial)
    for field in initial:
        torch.testing.assert_close(commands[field], initial[field])
        torch.testing.assert_close(peer_commands[field], running_peer[field])
    torch.testing.assert_close(commands["actuation_forces"], torch.tensor([[2.25, 1.5]]))
