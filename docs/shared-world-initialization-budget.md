# Shared World initialization budget

`task_config.shared_world_initialization_timeout_s` is an optional positive,
finite number of seconds. It defaults to `None` (disabled), preserving the
existing phase timeouts and behavior. It applies only to shared Worlds, not
the legacy one-process-per-environment path.

For example, this sets a 1,800-second cutoff per World; it is an example,
not an established timeout for every task:

```yaml
task_config:
  shared_world: true
  shared_world_initialization_timeout_s: 1800
  shared_world_camera_timeout_s: 300
  shared_world_timeouts:
    startup: 1200
    reset: 1500
    call: 600
```

The existing phase and camera limits still apply. Increasing only this value
does not extend a smaller existing `shared_world_timeouts` or
`shared_world_camera_timeout_s` limit. In the example, the first cold camera
capture still stops at its own 300-second limit if it arrives before the total
deadline; these numbers are configuration examples, not completion guarantees.
Without overrides, startup defaults to 600 seconds, reset to 900 seconds,
call to 120 seconds, and the per-camera timeout to 30 seconds. Setting the
initialization budget to 500 seconds does not mean every World is allowed to
wait 500 seconds: any earlier phase or camera limit still takes precedence.

For **each World**, a single monotonic deadline starts when its `SharedWorker`
constructor begins and ends after the first successful `get_obs` or `step` that
returns an observation. No extra reset, scene sampling or RNG call is made.
The configured time covers World creation, the first reset(s), the first
observation, and all idle/caller waiting between those calls. In a grouped
vector, World construction is currently sequential: earlier Worlds can spend
budget waiting for later ones. Ray actor scheduling before the `SharedWorker`
constructor, other RLinf setup before that constructor, and cleanup after
failure are outside this World budget.

During initialization, startup, reset and call RPC deadlines are the earlier
of the existing phase limit and the same initialization deadline. The existing
per-camera cold-capture deadline can also expire first. A timeout reports its
phase and either `initialization_timeout`, `timeout` or
`cold_capture_timeout` in `robodojo_failure`; progress logs report phase,
elapsed time, budget and remaining time. An initialization timeout invalidates
the World and invokes the existing bounded cleanup protocol; a group remains
subject to group-wide fail-closed handling. Cleanup failure is still possible.
The message's elapsed time may include cleanup after the deadline.

This option does **not** start an idle watchdog: an expired World that receives
no further calls stays allocated until the next operation or explicit close.
The next operation checks the original deadline, fails before sending an RPC,
and cleans up. Python process creation itself, CPU deserialization and external
Ray scheduling are not hard preempted by this timer. Normal OS scheduling can
delay detection. An outer controller may impose a separate job deadline; it
must account for cleanup and cannot assume atomic rollback of a partial step.

The configured budget is an operational cutoff, not a promise that any task
will initialize within 500 seconds or another particular duration. Choose it
from workload-specific measurements, including cold caches and contention.
No scene validation, action, observation or rollout-quality equivalence is
established by meeting the deadline.

## Replacing an initial World

Set `task_config.shared_world_startup_retry: true` to allow one fresh attempt
for a `reset_dr_fast` vector before its first observation. The option defaults
to false. Enable a rolling `shared_world_log_monitor` and set its directory
to a private writable path. With random sampling, specify a nonnegative
`layout_rng_seed`.
Both attempts use the same configuration, globally indexed lane RNG offsets,
and full-vector initial reset request. With the same asset inventory, this reproduces the
sampled layout and simulation seed for each lane. Physics and rendered pixels can still vary.

A phase timeout during construction, a first all-lane reset, or its first
observation can qualify. An inherited-stream Kit gate Error can qualify when
its complete recognized summary contains exactly one Error and zero Fatal
records. A timeout requires positive evidence of zero recognized Error/Fatal
records in both the complete inherited streams and every original World’s
closed native Kit file. A recognized gate Error may have one identical native
record. A file-only Error/Fatal or Python traceback vetoes replay, including
one from a different World in the same group. Application errors, total
initialization timeout, ambiguous or
incomplete gate evidence and unknown cleanup status propagate to the caller.
When configured, the initial vector shares an absolute monotonic initialization
deadline across both attempts, including per-World log preparation. The owner,
supervisor and native worker recheck it before starting their next process or
native application. Without that budget, each attempt has its own
phase deadlines, followed by bounded teardown.

The runtime requires the supervisor's successful teardown receipt and, when a
handle exists, confirmation from its close method. For a group, it discards
all results, closes every World and requires every submitted peer in the failed
batch to have completed successfully. It then reconstructs the entire group.
A step, partial or second reset, a seed/topology query, or the first delivered
observation permanently disables replay. Concurrent close cancels recovery.
An action is submitted at most once.

Each World gets a fresh private native Kit file under
`save_dir/startup_<id>/attempt_<n>/`, including separate files for grouped
Worlds. Set `save_dir` to a private durable filesystem to keep the files after
a job exits. IsaacLab requires a path without whitespace for this argument.
The runtime rejects an explicit `kit_args` override of `/log/file` when the
option is enabled. Each World also gets a private subdirectory under the configured rolling log
root. After teardown, the retry path checks the monitor receipts, full retained
stdout/stderr, native path banner and native command line. Evidence I/O has
a five-second cutoff per preparation or whole audit, with a 64 MiB read limit
per file. A missing, rotated-away, oversized or incomplete source propagates
the original error. The original exception and traceback are logged before
replacement. If the replacement fails, the raised error carries
`robodojo_initial_failure` with the first failure's metadata.
The live gate acts on recognized inherited stdout/stderr records. The closed
native-file check decides whether to replace a failed startup. Verdicts on a
successful rollout's full native log require an end-of-run audit.
