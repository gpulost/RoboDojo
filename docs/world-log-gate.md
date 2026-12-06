# Optional per-World inherited-stream gate

This is an opt-in experimental safety feature. It does not claim coverage of
all Kit logging: only stdout/stderr inherited by the World's spawn process and
its descendants, and only the tested Isaac 5.1 timestamp + elapsed-ms +
severity + channel text format, are interpreted. Unknown lines remain in the
original stream files and are counted, not labeled as errors. A Kit sink or
descendant that redirects its streams elsewhere is outside the gate. If a
World replaces or closes its inherited stdout/stderr, loss of coverage is
treated as a failure and the World is stopped. Whether Isaac 5.1 does this
in every deployment is not established by the CPU tests.

Set an existing, writable, absolute private directory visible to each local or
Ray actor:

```yaml
task_config:
  shared_world_log_monitor:
    directory: /absolute/path/to/private/world-logs
    fence_timeout_s: 5.0
    max_bytes: 268435456  # per World, default 256 MiB
    retention: full  # optionally use rolling for a bounded raw tail
    graceful_teardown_s: 5.0  # bounded gate-fault cleanup window, max 15 s
```

Omit the option (or set it to `false`) to preserve the existing behavior. Each
World supervisor creates a distinct private subdirectory containing raw
`stdout.log`, `stderr.log` and `monitor.json`. The raw files retain warnings,
unknown text, and diagnostic fence bytes. Enabling the gate redirects World
stdout/stderr to these files rather than the original combined trainer output;
users must inspect/collect the files. Never put secrets or private logs in Git.

The dedicated supervisor redirects OS fd 1/2 **before** spawning the Python
World. Nonblocking readers drain the pipes into a bounded queue; a separate
writer stores bytes. Known Kit Error/Fatal, I/O failure, queue overflow,
detected data loss, early stream close and a failed/timed-out fence invalidate the
World and are reported in the owner's existing exception chain after the
supervisor attempts to reap the process tree. Warnings are not generically fatal.
Once the supervisor processes a recognized gate failure, it shuts down the
dedicated worker RPC and fence endpoints to prevent later replies and wake a
worker that is able to leave its current operation. A record can be detected
after a response fence ACK but before the supervisor acts; that response can
still be delivered and cannot be revoked. It waits at most
`graceful_teardown_s` for worker cleanup, then uses the existing bounded
process-group termination path if the worker is stuck. A timeout is recorded
as cleanup failure even when subsequent process reaping succeeds; the original
Kit Error remains the primary failure. An owner may receive the final error
after this bounded cleanup. If independent owner cancellation wins before the
gate event is recognized, the existing immediate cancellation path still
applies.

`monitor.json` reports whether this graceful window was attempted and whether
the worker exited or timed out. An `exited` outcome establishes neither
error-free Kit graph teardown nor absence of Python tracebacks; inspect the raw
streams and independent cleanup evidence. Other owners remain isolated, while
a World failure still invalidates its entire shared vector group.
After bounded stream finalization, the exception metadata includes bounded
recognized Error/Fatal totals (including the first event) and same-World
secondary severity counts when available; group dispatch supplies the World
index. Counts cover only recognized inherited streams and can be marked
incomplete. A failure detected after an exception has already been delivered
cannot update that exception; the final raw logs and receipt remain the
evidence for later events.
An escaped descendant in a separate session can remain alive after the bounded
cleanup reports failure; do not treat that result as proof that every
descendant was reaped. Follow the Job owner's resource cleanup procedure.

For each RPC response the World writes one small random-token fence marker to
each pipe after flushing Python stdout/stderr. The writer acknowledges only
after the reader has processed both markers and all earlier queued bytes have
been stored. Thus an already-written, complete, recognized Kit Error preceding
the markers cannot be hidden behind a successful RPC response. The markers are
smaller than `PIPE_BUF`; the runtime uses a random 128-bit token and sequence
number to disambiguate them. The files contain the exact inherited bytes,
including these binary markers; removing them is only a presentation operation.

This is **not** an atomic barrier for logs that have not reached the pipes:
native/C stdio buffers, asynchronous Kit logging, partial lines completed later,
independent Kit sinks and descendants that write after the markers may emit an
error after a result has already been handed to the caller. Detection later
invalidates the World but cannot retract consumed training data. The diagnostic
fence introduces extra per-RPC latency and disk traffic; benchmark before use.
It is not a security boundary against a malicious process that can read its own
token.

A failure in one independently owned VectorEnv leaves another owner running.
Within one `_SharedWorldGroup`, a partially completed parallel step can leave
peers at different states: the existing group fail-closed policy discards the
result and closes all grouped Worlds; it does not promise unaffected peers
continue inside that same vector. Separate owners are required for that
isolation.

An unterminated final ordinary line is preserved and counted as unknown rather than assumed to be an error or data loss. A complete, recognizable Kit Error/Fatal record without a final newline is still detected at EOF.

The 256 MiB per-World default is a reliability guard for an explicit opt-in,
not a guarantee suitable for arbitrary training duration: once the combined
raw stdout/stderr bytes exceed the limit in the default `full` mode, the gate fails closed and terminates
that World. The receipt records the configured limit, observed/stored/discarded
bytes and average observed bytes/second over the World lifetime; the latter is
not a steady-state throughput estimate. Configure the limit for the workload,
storage and number of Worlds; do not infer a safe long-run duration from a
short probe.
Each RPC itself adds 110 raw marker bytes. At 20 RPC/s this alone is about
181 MiB per World per day, filling the default cap in roughly 1.4 days;
application output adds to this rate.

For a long-lived World, opt into `retention: rolling` in the same monitor
configuration. The reader classifies the inherited stream throughout the
World's lifetime, including bytes that will later age out of the stored log.
The writer keeps two chronological segments per stream, each up to
`floor(max_bytes / 4)` bytes. The minimum total budget in this mode is 16 KiB.
Once both segments fill, the writer replaces the oldest segment and continues.
The budget covers logical raw file bytes and excludes filesystem overhead
and the receipt. The asynchronous writer queue in both modes independently
holds up to 256 items with raw pipe reads of up to 64 KiB each. The names are `stdout.tail.previous` (when present),
`stdout.tail.current` and their stderr equivalents. Read the previous
segment first. Queue overruns, write or rotation failures, broken fences
and World deadlines continue to invalidate the World.

When the 256-chunk queue fills, the reader waits up to 200 ms for the writer
to make room. The OS pipes apply backpressure to native writers during this
wait. A timeout still fails the World, records the first missing byte offset
and invalidates any later fence. The `writer_queue` fields in `monitor.json`
report the queue capacity, wait count, total time and longest wait.

In a completed rolling-mode `monitor.json`, `retained_ranges` gives each
stream's half-open byte interval `[start_offset, end_offset)` from process
startup. `start_offset` counts bytes deliberately evicted. `observed`,
`counts` and `stored` are lifetime counters. `stored` counts the bytes
confirmed by positive write returns, including a short write before a later
I/O error. It measures writes to the OS and provides no fsync durability
guarantee. `discarded` counts bytes
rejected at ingestion. `stream_integrity_complete` concerns ingestion and
write integrity. Consult `full_raw_history_available` separately before
claiming complete raw evidence. A receipt produced before the writer stops
has unavailable ranges. A stream with a writer queue gap reports null offsets
and the first rejected byte's original position. Later stored bytes can follow
a hole. The renderer labels its output as a tail and
reports both offsets. A tail can begin inside an application line or fence.
At an uncertain start, bytes consistent with a partial private fence suffix
are separated from the display stream and preserved verbatim as hex in
`possible_leading_fence_suffix_hex`. Such bytes could also be application
output. The tail view can contain other binary data. If creating a new segment
fails after the previous segment has been renamed, the final stopped monitor
may record a nonempty previous segment and a zero-byte absent current segment.
The renderer verifies the retained segment length, labels this recovery
`absent_zero_byte_current`, and carries the source failure and integrity
status into `view.json`. Missing segments with recorded bytes fail validation. Lifetime severity totals still cover
recognized records, including evicted ones, when their completeness flag is
true. Use full retention for an independent audit of every raw line.
Rolling bounds stored history and uses the same per-RPC fence. Its impact
on production throughput requires measurement on the actual workload.

Log records are recognized even when a prior native progress message lacks a
newline and the exact tested Kit record follows it on the same byte line.
Because stdout/stderr provide no authenticated source identity, a program that
prints or quotes the same complete timestamp/severity/channel shape can trigger
a conservative false positive. Partially emitted/unrecognized prefixes remain
unknown; an Error not yet completely present before the fence can be detected
later but cannot revoke an already returned result.
For repeated fences on one unterminated line, recognition retains an overlap
larger than the maximum supported header; byte searches and storage still have
costs dependent on the length of the outstanding line.

Raw logs contain NUL-delimited binary fence bytes and may be reported as binary
by text tools. Preserve them as evidence. An explicitly derived, separate view
can remove only the markers matching the private receipt token and records both
raw and view SHA256 values; the raw files are never changed:

```bash
python -m robodojo_runtime.render_log_view /private/world-dir /private/new-view-dir
```

Receipt creation happens after bounded reader/writer finalization and publishes
through an atomic replacement. If receipt storage blocks or fails, the owner
fails closed; an absent receipt or an `alive` thread flag means evidence may be
incomplete. `live_pid` or `live_start_ticks` may be null if process identity
could not be acquired. The receipt is a bounded snapshot, not a claim that all
external sinks or supervisor failure paths were visible.

# Timestamp parsing boundary

The stream parser accepts ISO UTC timestamps with no fractional seconds or
one to nine fractional digits. Its elapsed-time field is limited to 32 bytes
and its ordinary channel field to 512 bytes; other shapes are unknown. A
recognized Error/Fatal prefix through the channel's opening `[` fails closed
even if the channel is incomplete or exceeds that bound. The fractional
formats have synthetic CPU coverage but have not been observed in this GPU
run. A matching string in ordinary application text is indistinguishable from
a genuine Kit record and is handled conservatively as such.

This parser and group-close error accounting changed after GPU commit
`306c81a`; their synthetic CPU coverage does not establish GPU validation.
When closing a group, a World event error with `cleanup_status=completed`
is reported once and retained separately from actual cleanup failures. A
later World cleanup failure remains visible even if an earlier World reported
an event error. Existing asynchronous logging and teardown limitations apply.
