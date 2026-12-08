# Fold cloth reset parity: validation contract

Status: diagnostic-only implementation; no GPU parity result is claimed. Fold
direct reset fails closed by default. Opting in to diagnostics does not make
the implementation suitable for production use. The previous image-only capture
used the same layout and seed but showed different cloth geometry. A successful
capture, reset or USD readback alone does not establish parity.

## Inputs

- Run `fold_clothes` with the official asset manifest, and
  `fold_clothes_random` with the exact conditioned asset manifest and mass
  profile used by the corresponding multi-env run. Keep a separate native
  official-asset arm for the random task; it is a different asset condition.
- Fix runtime commit, immutable image, task, layout bytes/hash, simulation seed,
  GPU type, PhysX settings, material and asset manifest SHA for every arm.
  Put the pinned manifest path and SHA in
  `shared_world_cloth_asset_manifest` and
  `shared_world_cloth_asset_manifest_sha256`; enable both
  `shared_world_settled_cloth=true` and
  `shared_world_cloth_diagnostic_mode=true`. Missing or changed bindings must
  fail. The World topology must report
  `settled_cloth=native_candidate_unverified_diagnostic`.
- Use one PRO6K in queue `aihcq-qwsdq6rjvse5`; do not alter the sealed r4
  capture batch. Use an independent stage, exact Job receipt and private logs.

## Single-card checks

1. Compare native 1×1 with fast 1 World × 2 lanes at the first observation for
   layout/seed 0, then at least one different garment model and seed. For the
   random task repeat with its conditioned assets on both sides. Save native
   and fast per-particle world positions relative to lane origin, velocities,
   garment transforms and enabled state; also save rigid, robot and camera
   states, physics ticks and main-camera images. Check shapes and finiteness,
   and compare positions/velocities to 1e-5 absolute before any action.
2. Verify actual solver-side particle state independently of USD write/readback.
   Record authored and solver rest points or spring rest lengths before and
   after installation; determine whether re-enabling cloth changes rest shape
   or constraints. Check velocity coordinate conventions with a controlled,
   nonzero velocity and its measured first physics-step displacement, including
   a rotated mesh frame. Do not mark parity if the solver API cannot expose
   the required state or if its behavior is inconsistent.
3. Advance both paths with an identical, recorded fixed action sequence and
   compare garment particles, velocities, rigid/robot state and images at the
   first, tenth and fiftieth control steps. Report each actual error and any
   failed tolerance; PhysX contact/solver caches can still differ after state
   restoration. Visual similarity alone cannot pass this check.
4. In the 2-lane World, move both lanes into noninitial states, record lane 1
   particles/velocities, rigid/robot state, camera state, global and per-lane
   RNG, and physics tick; warm-reset only lane 0 to a known layout/seed.
   Require the same tick and unchanged lane 1 state/RNG immediately afterward.
   Repeat for a different layout/seed, including a cache hit and a cache miss;
   compare the reset lane against a new native reset for the same identity.
5. Compare peer continuation against a separately initialized 2-lane control
   with identical prior actions and no peer reset. Record the same state after
   1, 10 and 50 identical peer actions. Treat any extra physics step, peer
   change or unverified particle velocity as a failure.
6. After the single-World checks pass, repeat with the requested 2 World × 8
   lane geometry, verify two distinct World owners and selected lanes, capture
   each complete World and individual env images, and check teardown/VRAM.

Keep candidate-generation time, cache-hit warm-reset time, GPU memory, raw
receipts and independent checks separate from historical rollout speed. A
cache miss runs a native candidate and may be much slower than the old direct
reset. Do not replace report images or mark either task equivalent until the
matching checks pass and the source/asset conditions are labeled.
