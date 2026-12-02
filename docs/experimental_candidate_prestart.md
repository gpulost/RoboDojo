# Experimental candidate Kit prestart

`task_config.shared_world_prestart_candidate: true` enables an optional,
per-World, single-use candidate Kit process after a successful reset. The next
reset sends its already-selected layouts and seeds to that process, which builds
a new scene and uses the normal settle/export path. The default is `false`.
This option is experimental and is not an established performance or quality
claim for production rollouts.

If startup fails or readiness times out before the request is sent, the pending
process is reaped and the normal fresh candidate is used. After a request is
sent, communication or cleanup failure is reported rather than silently
retrying; camera timeouts and unstable layouts keep their existing retry rules.
An unused process is terminated and reaped when its World closes. Parent-death
handling follows the existing candidate process model. Kit uses the existing
candidate fast-shutdown setting; this does not demonstrate a clean normal Kit
teardown.

Prestarting may overlap Kit initialization with model inference and simulation,
but the process consumes additional host/GPU resources and may affect peers.
Only enable it after validating peer physics, cameras, retries, memory and full
rollout outcomes at the intended concurrency and topology.
