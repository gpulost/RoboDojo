# Optional allocator exec audit

When `ROBODOJO_EXPECT_MALLOC_ARENA_MAX` is absent, no audit runs. When set to
a positive integer, each shared World and reset candidate requires
`MALLOC_ARENA_MAX` to match both the current environment and its original
Linux `/proc/self/environ` from process exec. A mismatch fails before Kit
initialization; a success logs only role, PID and the requested value. This
proves inheritance at exec, not which allocator handled every native allocation.

This is an opt-in diagnostic for a proposed allocator setting. It does not
establish camera or closed-loop policy equivalence; validate those separately.
