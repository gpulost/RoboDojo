# Random laptop three-model native pool candidate

The isolated `store_laptop_and_headphones_random` benchmark may set `native_benchmark_laptop_pool: true`. Its verified 30-layout official inventory contains laptop models 1, 2 and 3. This candidate constructs all three before PhysX starts, then selects the saved model on reset; the other two are parked far below the scene, hidden, and have gravity suspended with the original values retained. It audits any added gravity schemas, pose, visibility, joints, and gravity states.

This is a correctness candidate, not an unchanged native baseline: it adds two resident actors and can apply PhysX rigid-body schemas. GPU, contact and closed-loop equivalence are unverified. Any later performance comparison must disclose these native-arm changes and separately identify the fast arm's assets and runtime. Fixed-action replay evidence and an independent GPU host verdict are required before considering a further comparison.
