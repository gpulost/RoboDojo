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

### Combined failure close, initialization budget and optional log gate

When the worker has returned a failure reply, a bounded orderly close is tried
before forced fallback. If the gate reports an additional Kit event during that
close, the worker error stays primary and the event is recorded in
`secondary_kit_events`; its `world_index` is `None` when unavailable. Group
cleanup retains this event and appends independently observed peer events,
including each event's cleanup status. A failed peer cleanup still makes the
group cleanup fail. These fields contain severity and status, not raw logs.

A gate failure discovered asynchronously by the supervisor can happen before
a worker failure reply and still follows the supervisor abort path. Merging
these features does not imply that path is traceback-free. The total
initialization deadline remains an additional limit; neither it nor a completed
cleanup proves that escaped descendants were killed. GPU validation must pin
the combined commit and assess raw logs and resource cleanup independently.

When multiple World calls fail concurrently, group cleanup is initiated and
completed futures are sampled for secondary Kit events after a bounded
one-second diagnostic drain. Exact duplicate event records are suppressed;
`unobserved_peer_worlds` identifies peers whose futures did not finish in that
window. This diagnostic bound does not turn an unobserved event into proof that
no Kit error occurred. A Python interrupt during one World close does not skip
close attempts for its peers. Handles with unsuccessful or unknown cleanup
are retained for diagnosis, and the interrupt is re-raised after peer attempts;
no claim is made that these handles or escaped descendants have been reaped.

The one-second bound applies to diagnostic waiting after attempting to close
the controlled World RPCs; Python cannot kill a stuck thread via
`ThreadPoolExecutor.shutdown(wait=False)`. A future still marked unobserved
may continue running, and Python interpreter exit can wait for that thread.
Such a case is unresolved resource cleanup, not proof of no thread leak; the
Job owner must reconcile the owning process and its descendants.

If a gate failure and an initialization or camera timeout are both observed
while unwinding, the gate remains primary under the existing priority policy;
`secondary_failures` retains the timeout category, phase and cleanup status.
These records describe observations and do not establish which event caused
the other. An explicit worker startup failure received before cleanup stays
primary, with an observed Kit event included as secondary. Submitting only
part of a World batch to the executor is also treated as a failed group: all
World close operations are attempted and diagnostics cover only submitted
futures.
