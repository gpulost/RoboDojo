# Experimental batched control-state reads

`ROBODOJO_BATCH_CONTROL_READ=1` enables an experimental shared-world control
read in the vendored `RobotManager`. The default remains disabled. Before
building a frame's interpolation sequences, it snapshots each target robot's
raw joint-position tensor to CPU once for all selected lanes. It then uses the
same arm/gripper indices, per-lane interpolation, clipping and mimic formulas.
No simulator step is performed between the original reads or the new snapshot.
The implementation rejects a substituted `RobotManager` class, so a custom
getter cannot be silently bypassed. No snapshot is made when interpolation is
disabled. Sparse controls remain supported.

The vendored `get_joint` and `get_end_effector_real_val` only clone and read the
joint-position tensor; they do not set force, update mimic joints or write
simulator state. Mimic targets are still calculated by the original expansion
logic. CPU tests check every resulting substep for exact equality. This does
not prove GPU or closed-loop equivalence: validate real action replay,
terminated/truncated/success flags, observations, simulator state and timing
on each supported task and hardware before production use. In particular,
concurrent GPU work, cameras, contact behavior and renderer nondeterminism
require measurement. If parity or speed does not pass, leave the switch disabled.

For an expensive diagnostic, set both `ROBODOJO_BATCH_CONTROL_READ=1` and
`ROBODOJO_BATCH_CONTROL_AUDIT=1`: before each simulator action, the runtime
constructs both versions against the same physics boundary and requires exact
nested equality for every per-substep control, raising before applying the
control if they differ. This doubles control preparation and is unsuitable for
performance measurement; run a separate audit-free timing comparison.
