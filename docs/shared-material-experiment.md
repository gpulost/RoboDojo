# Shared physics material experiment

`ROBODOJO_SHARE_PHYSICS_MATERIAL=1` is an opt-in experiment. It reuses a
stage-local PhysicsMaterial only when static friction, dynamic friction and
restitution match exactly. It keeps individual rigid bodies, shapes, poses,
scales, collision groups and per-object bindings. The default creates one
material per object as before. The cache clears on USD stage change and rejects
an existing prim at its generated path.

Shared material identity could affect mutable attributes, USD bindings, contact
combination or third-party code. Do not use it for a production rollout until
actual task assets, all authored material attributes, collision/contact
trajectories, reset, observation and terminal semantics have been compared.
The CPU cache test does not establish simulator equivalence or performance.
