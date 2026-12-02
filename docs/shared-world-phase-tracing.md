# Shared-world phase tracing

Set `ROBODOJO_PERF_TRACE_DIR` to an existing writable private directory to
record optional wall-clock phase timings. The default is disabled. Each
process writes `phase-<pid>.jsonl`, one record per outer call, aggregating
nested calls in memory. Trace contains process ID, monotonic timestamps, phase
names, call counts and inclusive durations. It does not contain actions,
observations, seeds or task configuration. Missing/unwritable trace directories
do not affect execution; ensure trace records exist before using results.

`world.reset` includes `candidate.lifecycle`, which includes process startup,
the child candidate's work, response transfer and reaping. The candidate
process independently records `candidate.native_init`, `candidate.settle`, and
`candidate.export`. Its parent is responsible for measuring process teardown.
`world.apply_reset` applies the exported state to the live World. `world.step`
includes `control.sim_step`, the combined control update, physics simulation and
render work in the native `step` call; it is not a standalone PhysX timer.
`world.capture` includes `camera.render` and `camera.get_obs`.

Durations of nested phases overlap; do not add them to the parent, and do not
sum timings from concurrent World processes as if they were end-to-end wall
time. Monotonic timestamps align processes on the same host only. Tracing adds
clock-reading and output overhead; establish A/A baseline and observer-on/off
parity, and report measurement sample counts and boundaries. Use fixed actions,
seeds and termination rules to validate environment parity before making
closed-loop claims.

The child `candidate.settle` includes both `candidate.task_reset` (which may
launch the simulation) and `candidate.setup_scene`. Within setup, the collector
separates layout stability, warm renders, simulation steps, subsequent renders,
and observation reads. Camera retry time is included in observation. These
subphases remain wall-clock measures, not independent GPU profiler timings.

`ROBODOJO_PERF_MEMORY_DIR` independently enables process `smaps_rollup`
snapshots at preallocation, pool spawn, collision-group setup, simulator launch
and pool initialization boundaries. It records aggregate RSS/PSS, anonymous,
private/shared, swap and transparent huge-page counters only. Reading smaps can
add overhead; use separate on/off runs and do not interpret RSS as private heap
or automatically attribute anonymous pages to a particular allocator.

During simulator construction only, opt-in deep tracing temporarily wraps
IsaacLab and Isaac Sim reset, the two startup renders and scene update methods;
all methods are restored even when startup fails. Nested wall durations and
optional process memory points help distinguish core reset from render and
scene update, but `core_reset` may itself include multiple native operations.
It does not edit installed Isaac code or identify a specific native allocator.

`ROBODOJO_PHYSX_CACHE_AUDIT_DIR` writes each NativeEnv process's effective
local mesh cache, UJITSO path, enable flags and cooking process-count settings
once after Kit starts. It does not change those settings and missing records
must be treated as missing evidence. Cache directories are external runtime
data, not repository assets; audit version, persistence, hit/miss and physical
parity before sharing cache content between workers.
