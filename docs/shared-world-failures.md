# Shared World failure handling

Failures are propagated as the existing `RuntimeError` or `TimeoutError`; they
never produce synthetic observations, rewards, done flags, or inferred action
counts. Remote native exception details remain a formatted traceback string,
not the original Python exception object or its chain.

Shared-worker failures carry a `robodojo_failure` dictionary on the exception:
`phase`, `category`, `state_invalid`, `cleanup_status`, and `kit_severity`.
The fields do not contain the remote traceback or asset paths. `kit_severity`
is `unknown` because a structured Kit logging stream is not connected. It does
not mean that the Kit log contains no errors or warnings. The exception's
existing message may still contain internal paths and must be handled as log
data, not copied into public telemetry.

After an RPC timeout or a step/observation failure the World is invalidated.
If the worker returned an explicit failure response, the owner attempts one
orderly close with the existing `shared_world_timeouts.close` budget (15 seconds
by default), shared between its acknowledgement and supervisor-exit wait. If
that close fails or times out, the owner falls back to the existing forced
process-group cleanup. The original failure is propagated, with a note if the
orderly close failed. Transport errors or timeouts still force cleanup without
an orderly RPC, because the worker may remain inside a partially executed call.
Forced termination can produce Kit/Python teardown errors; successful reaping
does not mean that teardown was clean.

A grouped batch invalidates the entire group after
any World fails, because peers may already have committed a step or reset.
Neither path retries a chunk or returns a partial vector. Already exported
training data is not rolled back; the caller must decide how to discard any
incomplete episode or batch. In the inspected RLinf `EnvWorker`, a failed
chunk is not published as a complete transition because publication follows
the successful environment call. Previously published transitions and actor
weight updates are not rolled back; asynchronous and pipelined training may
already have consumed them. Restarting training consistently requires the
caller's checkpoint and data-consistency policy. The worker offload path is
not in a `finally` block, so broader stage cleanup depends on its owner. A
later invocation must construct a new vector and start a new episode.

The only reset exceptions currently marked as pre-commit across the worker
protocol are exact `_CandidateUnstable` and `RandomSceneUnstableExhausted`
types when the resident is still marked usable. Other reset failures are
invalidated, including unknown wire metadata and older workers. A pre-commit
mark preserves the single-World candidate behavior; it is not a general proof
of global RNG equivalence. Groups still invalidate after any reset error.

`cleanup_status=completed` means the runtime's supervisor and owned worker
reaping protocol completed. `failed` means the runtime could not confirm that
cleanup completed; subsequent close calls preserve the failure. `unknown`
means a constructor failed without a usable cleanup receipt. None is a
GPU allocator, external service, or Kit-log health guarantee. Keep the
exception, cleanup status, and process-level logs when diagnosing incidents.

These changes have CPU and CPU-Ray tests. Real Kit/GPU/Ray fault injection and
the behavior of the full training pipeline still require validation.
