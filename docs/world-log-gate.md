# Optional per-World inherited-stream gate

This is an opt-in experimental safety feature. It does not claim coverage of
all Kit logging: only stdout/stderr inherited by the World's spawn process and
its descendants, and only the tested Isaac 5.1 timestamp + elapsed-ms +
severity + channel text format, are interpreted. Unknown lines remain in the
original stream files and are counted, not labeled as errors. A Kit sink or
descendant that redirects its streams elsewhere is outside the gate.

Set an existing, writable, absolute private directory visible to each local or
Ray actor:

```yaml
task_config:
  shared_world_log_monitor:
    directory: /absolute/path/to/private/world-logs
    fence_timeout_s: 5.0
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
supervisor reaps the process tree. Warnings are not generically fatal.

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
