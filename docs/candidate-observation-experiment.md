# Candidate setup observation experiment

This is a research option, disabled by default. When a disposable reset
candidate uses camera retry, `ROBODOJO_CANDIDATE_OBS_STRIDE=40` keeps the
first and final full observation in the default 200-step setup, instead of
reading all 40. It preserves all simulation steps and all render calls.
Non-candidate setup and the default setting retain the original behavior.

The intermediate full observations are not directly used in the exported
candidate state, but their capture may have renderer, camera readiness or
failure behavior. In particular, an intermediate camera failure may no longer
be discovered at the same time. Do not enable this in a production rollout
without a fixed-seed GPU comparison of raw state, object/robot poses and
velocities, camera transforms, instructions, observations, RNG, reward,
termination and peer-lane behavior; also separately test camera error/retry
and nondeterminism. A matching terminal image or a speedup alone is not proof.

`ROBODOJO_CANDIDATE_AUDIT_DIR` optionally writes private Python pickle
artifacts containing exported body/robot/camera states, instruction and RNG
state hashes. Never consume pickle from an untrusted source. This diagnostic
adds I/O and is not suitable for timing; use it consistently in parity runs
and perform a separate audit-free timing run.
