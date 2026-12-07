# Experimental native fill_egg_holder articulation binding

The opt-in `native_benchmark_articulation_rebind` condition is restricted to
`fill_egg_holder`, one lane and the native benchmark episode stream. It binds a
subsequent layout's single `egg_holder` model 0 to the wrapper and USD path
created by the first native scene initialization, after comparing its scale,
physics, visual and other identity fields. Unknown categories, multiple
instances, inconsistent identities, missing wrappers or paths fail closed.
Other task families and the fast arm do not enable this condition.

This is a benchmark-only diagnostic candidate: it changes the original native
layout-to-object binding, so its result must be labelled separately from an
unchanged native baseline. It preserves the task-class reset call, scene reload,
300 physics steps and native stability check. It does not alter `post_init`:
the source rereads current joint positions on each reload, and its implications
for reset equivalence require GPU observations. CPU tests exercise the binding
and real source methods with scene doubles; they cannot validate PhysX,
contact, visuals or full episode behavior. Production use and performance
claims require independent single-GPU runtime verification.

When this condition is enabled, the topology diagnostic reads the holder's
local pose, target pose, joint positions, joint velocities, and reinitialized
joint positions. Readback must not advance the physics tick. These observations
are outside the timed reset/step interval but make the run diagnostic-only;
they do not prove identical contacts or task success.

For every native stability rejection in this candidate, a separate diagnostic
snapshot records the bound holder and elapsed readback time before the existing
retry continues. Snapshot errors are recorded and never alter the retry
sequence. These readbacks are part of diagnostic reset time and must not be
used as throughput results.
