# Same-model native toaster replay

The optional native benchmark toaster binding reuses the existing toaster only
when model and authored configuration match the new layout. It preserves the
task reset, physics steps and stability check, and rejects a model change. It
does not create or park other models, so it is deliberately limited to a fixed
same-model diagnostic rather than the complete randomized task distribution.

The current `make_toast_random` failure happened with model 4 in both the cold
and first warm layout. A fixed-action GPU replay can check those two resets and
the toaster pose/joints without assuming that the next sampled layout also has
model 4. The independent fast-arm CUDA 700 remains unresolved. Readback adds
overhead and this diagnostic cannot be used as a throughput result or a claim
of closed-loop equivalence.
