# Same-model native toaster replay

The optional native benchmark toaster binding reuses the existing toaster only
when model and authored configuration match the new layout. It preserves the
task reset, physics steps and stability check, and rejects a model change. It
does not create or park other models, so it is deliberately limited to a fixed
same-model diagnostic rather than the complete randomized task distribution.

The observed `make_toast_random` failure switched from model 2 in layout 21 to
model 4 in layout 32. This same-model binding cannot repair or reproduce that
switch. The independent fast-arm CUDA 700 also remains unresolved. Readback adds
overhead and this diagnostic cannot be used as a throughput result or a claim
of closed-loop equivalence.
