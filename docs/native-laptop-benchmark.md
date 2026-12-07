# Standard laptop native reset rebind candidate

The isolated `store_laptop_and_headphones` native benchmark may set `native_benchmark_laptop_rebind: true` to bind the single existing laptop model 0 to the new saved layout instead of looking up a newly generated articulation path. The candidate checks category, model, physics, scale, visual identity, wrapper and path before changing the scene configuration. It leaves the original task reset and stability check in place. Diagnostic readback is on by default; a future performance run may disable it only after separate GPU evidence.

The official 55-layout inventory checked for the measured standard task contains a single laptop model 0 identity. The `_random` task contains three different models and is intentionally excluded from this single-model candidate. This is an experimental, conditional native baseline: GPU behavior, fixed-action replay, contact and closed-loop parity have not been established.
