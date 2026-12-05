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

## Native Kit readiness

A shared World can check the native Kit readiness flag before constructing its
task scene. Set `task_config.shared_world_kit_ready_timeout_s` to a positive
finite number of seconds. The default is `null`. A ready application does one
`IApp.is_app_ready()` query. A pending application advances the Kit main loop
on the owning thread until readiness or the local deadline. A query or update
failure and a late return from an update all fail the startup. The external
worker startup or candidate timeout bounds a blocked native update.

The check runs for resident and candidate task scenes, including a prestarted
candidate when it receives a scene request. It retains the configured rendering
experience. A Kit application can report an Error and still become ready. The
World log gate handles recognized Error and Fatal records on the captured
worker streams throughout rollout.
