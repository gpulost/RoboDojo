# Experimental native toaster pool

The `native_benchmark_toaster_pool` option is isolated to one native lane and
the `make_toast` and `make_toast_random` tasks. It builds the two catalogued
toaster models before the first PhysX play. The active task record is rebound
by exact model/configuration, while the other actor is kept invisible, far
below the scene and with its link gravity suspended. Activation restores the
captured gravity state. Native task reset, settling and stability checks remain
in place.

This changes native scene topology and adds `PhysxRigidBodyAPI` before play to
links that lack a readable gravity setting. It is a separate experimental
condition, not an unchanged native baseline. The source layouts cover models
0/1 for `make_toast` and 2/4 for `make_toast_random`; no other inventory or
configuration is accepted. The readback reports active and parked positions,
gravity overrides, added schemas and active joint state without stepping.

CPU checks cover catalog identity, selection and lifecycle only. Production
Kit must separately validate parked/active gravity, positions, joint state,
contact, reward and original fixed-action cold/warm replay for each task. The
extra actor may affect memory, scheduling or solver behavior. It is not yet a
throughput comparison or evidence of closed-loop equivalence. The fast-arm
`make_toast_random` CUDA 700 is a separate unresolved failure.
