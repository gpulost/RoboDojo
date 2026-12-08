# Experimental native button binding

`native_benchmark_button_rebind` is restricted to the isolated one-lane
`press_by_number` benchmark. It reuses the three existing SpringButton wrappers
by label and exact model/configuration identity, including the two distinct
model 2 instances. Missing, extra, mismatched or ambiguous actors fail closed.
It retains the original task reset, 300 physics steps and stability check.

This is a diagnostic condition, not a validated native performance baseline.
Its readback records target and actual poses and joint positions and velocities
for all three buttons, including rejected reset attempts, without stepping the
simulation. Readback adds overhead. A production GPU fixed-action cold/warm
probe must validate binding, joint state, reward and Kit logs before any paired
rollout is claimed. In particular, the original scene `post_init` reinitializes
articulation wrappers and can capture a current joint state as initial state;
the observations must check this behavior rather than assume cold equivalence.

After a separately accepted readback probe, a formal paired benchmark may set
`native_benchmark_button_readback: false` to remove diagnostic joint reads and
their overhead while retaining the same binding and the topology identity.
