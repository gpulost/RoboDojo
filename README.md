# rlinf-robodojo-runtime

RoboDojo environment runtime for [RLinf](https://github.com/RLinf/RLinf) and
[RPent](https://github.com/RLinf/RPent).

RoboDojo (`RoboDojo-Benchmark/RoboDojo`) is an Isaac Sim benchmark for dual-arm
ARX-X5 manipulation. Its Python code is a source tree whose top-level
directories (`env/`, `src/`, `task/`, `utils/`) are meant to sit on
`PYTHONPATH`; its dependency set pins Isaac Sim, RoboDojo's IsaacLab fork and
cuRobo to versions that conflict with the agent stack of any framework that
drives it.

This distribution is the RoboTwin-pattern answer — compare
`rlinf-robotwin-runtime` — in two parts:

1. The validated RoboDojo tree is vendored under `robodojo_runtime/_source`, and
   `robodojo_runtime.source_root()` hands back the directory to put on
   `PYTHONPATH`. RoboDojo's own imports (`import env.global_configs`,
   `from src.collect_client.collect_env import ...`) are untouched.
2. The simulator pins live in this distribution's `dependencies`, so an
   integrator's environment extra only has to name this package.

## Use

```python
import os
from robodojo_runtime import assets_root, source_root

os.environ["ROBODOJO_SOURCE_ROOT"] = str(source_root())  # optional override
os.environ["ROBODOJO_ASSETS_ROOT"] = "/data/robodojo"   # where Assets/ lives
```

Or from a shell, with the runtime installed in the interpreter that runs the
environment server:

```bash
export PYTHONPATH="$(python -c 'from robodojo_runtime import source_root; print(source_root())'):$PYTHONPATH"
export ROBODOJO_ASSETS_ROOT=/data/robodojo
```

`ROBODOJO_SOURCE_ROOT` overrides the vendored tree, so a developer checkout can
be used without reinstalling.

## What is not shipped

* `Assets/**` — the robot, object, material and layout data. Download it from
  the RoboDojo dataset and point `ROBODOJO_ASSETS_ROOT` at the directory that
  contains `Assets/`.
* NVIDIA's USD/material asset pack referenced by IsaacLab; see RoboDojo's
  `utils/ensure_usd_path.py` and `ROBODOJO_USD_ASSET_PREFIX`.
* Policy checkpoints, in particular the Pi_05 release.
* `XPolicyLab` — a separate checkout with its own launcher.

## What the vendored tree contains

This is not a pristine copy of upstream RoboDojo. Upstream's public release is
eval-only: it has no steppable environment client, and the integration needs
two things it does not ship. `SOURCE_LOCK.txt` records both, file by file:

* **an environment patch** — cuRobo planner, robot/scene/seed managers, the eval
  client and one task. Without it the wrapped environment does not reproduce
  the behaviour the recipes were validated against.
* **a collection client** — `src/collect_client/` plus
  `src/eval_client/traj_recorder.py`: a steppable environment built on
  RoboDojo's own `ObsManager`/`SeedManager`, and the trajectory/video recorder
  the environment server uses.

Both are MIT-compatible derivative work of RoboDojo; they are published here
with provenance rather than silently folded into the upstream files.

## Vendored patch

`env/global_configs.py` gains two environment variables, both defaulting to
upstream behaviour:

* `ROBODOJO_ROOT` — code root (defaults to `<parent of env/>`, unchanged).
* `ROBODOJO_ASSETS_ROOT` — data root that contains `Assets/` (defaults to the
  code root, unchanged).

This is what lets the code live in an installed wheel while the multi-gigabyte
scene data lives on its own volume. The exact upstream commit and the patch are
recorded in `SOURCE_LOCK.txt`.

## Licence

MIT, inherited from RoboDojo. See `LICENSE`.

## Simulator bridge (0.3.0)

`robodojo_runtime.bridge.VectorEnv(task_config, n_envs, env_seeds)` provides
`reset(env_idx=None, env_seeds=...)`, `get_obs()`, `step(actions)`,
`check_seeds(seeds)`, and `close(clear_cache=True)`. Importing the bridge
does not import Isaac Sim; construction starts AppLauncher before loading the
vendored environment. The bridge reuses the collection client and the native
observation, robot, scene and reward managers.

Set `task_config.task_name` and optionally `env_cfg_type` (default
`arx_x5`), `source_root`, `save_dir`, `cuda_device`, `headless`,
`max_episode_steps`, and `random`. Official reset seeds are layout IDs;
random reset selects a saved template and generates a fresh scene seed,
matching the RPent random-layout path. Random mode requires saved templates.

Actions have shape `(N,H,A)`, or four joint-key arrays shaped
`(N,H,width)`. The key/state order is left arm, right arm, left gripper,
right gripper; `action_dims` defaults to `[6,6,1,1]`.
Observations include `full_image`, optional wrist images, flat `state`,
`instruction`, and native `vision` including intrinsic/extrinsic metadata.
Step returns observations, chunk-total rewards, latched termination/truncation
arrays of shape `(N,)`, and per-slot info dictionaries. It never auto-resets.

By default one slot runs on the caller's main thread and multiple slots use
one spawned Isaac application per slot. Partial resets take a full, globally
indexed seed list.

### Fast reset for the 54 ARX-X5 tasks

Set `shared_world=True` and `shared_world_reset_mode="reset_dr_fast"` on
Isaac Sim 5.1 with CPU PhysX, headless rendering and one visible NVIDIA GPU.
One vector has one `task_name`. Every lane in its World runs
that task, with its own layout, simulation seed, reward state and episode
counter. To run different tasks concurrently, create a vector for each task.

Point `ROBODOJO_ASSETS_ROOT` at the directory containing `Assets/`. This
example runs two lanes of `stack_blocks` in one World, takes a hold action
from each lane's observed state, then resets only lane 1. Change `task_name`
to select another task. Three tasks use the additional asset settings below.

```python
import numpy as np
from robodojo_runtime.bridge import VectorEnv


if __name__ == "__main__":
    task_config = {
        "task_name": "stack_blocks",
        "env_cfg_type": "arx_x5",
        "shared_world": True,
        "shared_world_lanes_per_world": 2,
        "shared_world_reset_mode": "reset_dr_fast",
        "shared_world_pooled_geometry": "native_instance",
        "shared_world_capture_mode": "zero_delay",
        "shared_world_camera_timeout_s": 900,
        "shared_world_timeouts": {"startup": 900, "call": 930, "reset": 1800},
        "random": True,
        "eval_seed": 0,
        "layout_rng_seed": 20261204,
    }
    env = VectorEnv(task_config, n_envs=2, env_seeds=[0, 0])
    try:
        env.reset()
        observations = env.get_obs()
        actions = np.stack([obs["state"] for obs in observations])[:, None, :]
        env.step(actions)
        env.reset(env_idx=[1])
    finally:
        env.close()
```

On first reset the runtime inventories the task's saved layouts and
preallocates the object and fixture variants for each lane. A warm reset
applies the selected layout, restores robot and object state, and rebuilds the
selected lane's instruction and reward checks at the current physics tick.
This path skips the native settling steps and the layout-stability check.

RoboDojo `905080c` and RLinf `f649672` ran all 54 tasks with one World and two
lanes per task on a PRO6K. In the scored runs, 51 tasks passed on the first
World, two passed after a startup replacement, and `stack_bowls` failed during
startup. An independent run of `stack_bowls` with the same inputs then passed.
Together the 54 passing samples exercised 270 of the 2,690 saved layouts,
216 resets and 540 executed lane actions. The checks covered observations,
selective resets and the lane's return to action after its three-step time
limit. [Per-task results and original failure](https://github.com/gpulost/dexmalharness/blob/185ac6f52ade1a2428c1f5a4d0ef1af49d7ec62d/operations/robodojo-kit-readiness-20261206/cooperative-matrix-52/RESULTS.md)

51 tasks used the official inputs directly. The other three used the settings
below and `layout_rng_seed=20261309` to exercise the relevant assets during
the short rollout. [Asset preparation, configuration and verification](https://github.com/gpulost/dexmalharness/blob/185ac6f52ade1a2428c1f5a4d0ef1af49d7ec62d/operations/robodojo-phase1-task-matrix-20261204/conditional-inputs.md)

| Task | Inputs for the validated run |
| --- | --- |
| `fold_clothes_random` | Use the verified derived colliders for `card/00001` and `office_mail/00000` and supply their matching `rigid_mass_profiles`. |
| `sort_nesting_dolls_by_size_random` | Set `mdl_export_overrides["Assets/Material/material_0291/Rug_Carpet.mdl"]` to `"Rug_Carpet_Lines"`. |
| `pack_objects_into_box_random` | Set `mdl_export_overrides["Assets/Material/material_0508/Caoutchouc.mdl"]` to `"Rubber_Black_Matte"`. |

### World grouping and candidate resets

By default one live application advances all the lanes in a shared vector.
To schedule several worlds behind one RLinf rollout stage, set
`rollout.pipeline_stage_num=1` in RLinf and set
`task_config.shared_world_lanes_per_world` to a positive divisor of the number
of local slots. For example, 32 local slots with 8 lanes per world create four
Isaac processes. A step advances the four worlds concurrently and returns their
results in global slot order. A partial reset contacts only the affected worlds.
Grouped resets normally dispatch all affected worlds concurrently. Set
`task_config.shared_world_reset_concurrency` to a positive integer to cap the
number of reset RPCs in flight within this vector; for example, `1` serializes
their candidate preparation. It does not limit steps, other vectors or ranks.
It can increase reset latency and has not been shown to prevent GPU OOM.
`VectorEnv.world_topology()` queries the simulator PID and actual lane count of
each running world. If a group step or reset fails, recreate the vector because
a peer may have already advanced.

With `shared_world=True`, omitting `shared_world_reset_mode` selects the
`candidate` mode. It accepts `put_bottles_into_dustbin` and `general_pickup`.
Once the World is running, a candidate reset settles the requested layouts in
a temporary Isaac process on the same GPU, then installs the selected lane
states without advancing shared physics. For `put_bottles_into_dustbin`,
the live scene preallocates the ten official bottle models and static fixtures
per lane before physics starts, preserving actor identities across resets.
Inactive bottles are hidden and have simulation disabled. Shared mode requires
`headless=True` and scene-query support disabled, because disabled actors can
still be returned by scene queries. The reset process adds transient GPU memory
and startup time. Each shared worker requires Linux Landlock, the NVIDIA Vulkan ICD
and one visible CUDA GPU. Set `CUDA_VISIBLE_DEVICES` to the allocator's single
ordinal or full GPU UUID on a multi-GPU host. Inside the spawned workers the CUDA
and Kit device indices are both 0. The reset process inherits the live worker's
device-node restrictions and verifies that it resolved the same PCI device.
Fixed layouts replay saved poses and random mode samples saved templates
with fresh simulation seeds. For `general_pickup`, the full available layout
inventory determines the pool; the official 55-layout inventory contains 181
distinct Rigid/Clutter variants per lane, so memory and startup costs can be high.
No assets are included. The native 200-step limit and target-lift success check
remain in the task; `world_topology()` additionally reports `task_name` and
`native_step_limit` for this task.

### Layout and simulation seeds

With `reset_dr_fast` and `random=True`, each selected lane draws its layout and
simulation seed from its RNG, overriding the value passed in `env_seeds`. With
`random=False`, that value is both the saved layout index and the simulation
seed. To replay the random draws, start with the same layout inventory,
`layout_rng_seed` and `layout_rng_lane_offset`, then repeat the same sequence
of resets for each lane.

For repeatable random workloads, optionally set nonnegative integer
`layout_rng_seed` and `layout_rng_lane_offset`; the latter is the globally
unique index of this vector's first lane. Each lane receives a SHA-256-derived
random stream, independent of how lanes are divided into worlds. With no seed,
each stream uses system entropy as before. Random reset retries an unstable
candidate by advancing only the affected lane's stream. Every step's info
includes that episode's actual `layout_id` and `sim_seed`, including after a
retry; these are committed only after a successful reset. Identical streams do
not by themselves guarantee identical physical outcomes or matching episodes
after policies cause different reset schedules.

The optional `task_config.eval_seed` selects the **dataset layout directory**
`Assets/Eval_Layout/RoboDojo/<config_name>/<eval_seed>/` and defaults to `0`.
It must be a nonnegative integer; booleans, floats, strings and negative values
are rejected before workers start. It sets `collect_cfg.seed` consistently for
every World in the vector. `world_topology()` reports the value actually read
by the native seed manager. For example:

```python
task_config = {"task_name": "general_pickup", "env_cfg_type": "arx_x5",
               "shared_world": True, "shared_world_lanes_per_world": 2,
               "shared_world_reset_mode": "reset_dr_fast", "eval_seed": 1,
               "layout_rng_seed": 20261204}
```

An absent directory or a directory without layouts for the requested task
raises a `FileNotFoundError` naming the task, configuration and eval seed.
The caller must prepare and verify the corresponding assets first. `eval_seed`
does not change the independent per-lane `layout_rng_seed` stream, episode
simulation seeds, reset arguments or policy RNG. Conversely, changing any of
those other seeds does not change the eval layout directory. Pin the asset
revision and full source SHA alongside these settings for replay. Accepting a
configuration is not evidence that all layouts, tasks, or robot types in an
additional dataset seed have passed GPU validation.

### Cameras and worker lifecycle

The public VectorEnv currently rejects `shared_world_camera_mode="per_camera"`:
warm reset can leave pending pose synchronization that interferes with later
physics updates. The experimental implementation allocates a separate render
product for each lane's head and wrist cameras.
The default shared-world camera mode is `"tiled"`. Both layouts expose RGB,
depth, intrinsics and extrinsics in the same global lane order. Independent
products reduce the observed tile-position RGB shifts. Differences in pixel
shading and depth at object boundaries can remain relative to isolated slots.
On Isaac Sim 5.1 with CPU PhysX, per-camera capture publishes reset poses and
waits for the corresponding scene update without advancing physics. Warm-reset
RGB can still differ substantially from an isolated warm-reset reference; this
mode does not guarantee pixel parity.

Spawned processes require an application entry point guarded with
`if __name__ == "__main__"`. The shared world runs in one live Isaac process.
A dedicated CPU supervisor uses Linux pidfds and subreaper support to clean up
that worker's private process group, including any reset candidate still running
when the live worker exits. Each candidate inherits the live worker's session
and GPU assignment.

Shared-world deadlines are configured in the `shared_world_timeouts` mapping
inside `task_config`. Values are positive finite seconds and omitted keys use
these defaults.

| Key | Default | Covers |
| --- | ---: | --- |
| `startup` | 600 | Live worker initialization and readiness reply |
| `call` | 120 | Ordinary RPCs such as `step`, `get_obs`, and `check_seeds` |
| `reset` | 900 | Full reset RPC, including candidate preparation, cleanup, and live restore |
| `candidate` | 600 | Total budget for candidate startup, settling, snapshot transfer, and any retry |
| `candidate_close` | 30 | Graceful candidate teardown after a complete result arrives |
| `close` | 15 | Close acknowledgement and, separately, graceful Kit exit |

The RPC deadline applies to sending the request and receiving the complete
reply. A live RPC timeout or disconnect closes the shared vector and starts
bounded cleanup. Create a fresh `VectorEnv` before continuing. A candidate
timeout that reaches the caller as a reset error leaves a usable live scene
eligible for retry because the candidate runs before live restore. Allow room
in `reset` for the candidate budget, candidate cleanup, and live restore when
tuning for slower hosts. Once a complete result arrives, each candidate has a
separate `candidate_close` grace for teardown; this grace is not part of the
`candidate` deadline, but the outer `reset` RPC deadline still applies and can
end it early. A forced or nonzero candidate exit always rejects its snapshot and
invalidates the live world. Forced cleanup uses a two-second termination grace
followed by up to three seconds for kill and reaping.
If a candidate exhausts its bounded camera-readiness attempts, the runtime
reaps it and tries one fresh candidate with the same layouts and seeds within
the remaining candidate budget. Other errors do not trigger a camera rebuild.
For `random=true`, a candidate with a confirmed unstable layout resamples only
the failed lanes, using temporary lane RNGs. At most eight layout selections
are tried under the same candidate deadline; each selection may itself use one
camera-readiness rebuild, for at most sixteen candidate processes. Successful
reset commits the selected RNG states; exhaustion reports an unstable scene and
leaves the live scene and its lane RNGs unchanged. Fixed-layout resets do not
resample layouts inside the runtime.

Live-world image readiness defaults to 30 seconds **per frame**, with at most
20 attempts. For complex scenes set, for example,
`task_config.shared_world_camera_timeout_s = 180`. When this option is supplied,
the default `shared_world_timeouts.call` increases to at least the camera
timeout plus 30 seconds. An explicitly configured call timeout must exceed the
camera timeout, or construction fails. The absolute RPC deadline is transmitted
to the spawned world on the same host using its monotonic clock; each frame's
remaining budget is capped by that deadline, reserving one second for an error
response. Cold tiled capture can warm up 64 successful frames: the camera limit
applies to each frame, while the RPC deadline covers the entire operation and
may end warmup earlier. A single blocking render cannot be interrupted in Python;
the parent RPC timeout remains the final bound and aborts the worker. Retry and
recovery logs include the lane, frame, attempt and effective budget. This option
does not change the candidate scene's separate camera-readiness budget.

For `shared_world_capture_mode=zero_delay`, the World sends its first capture's
absolute camera deadline to the owning process. The owner enforces that budget
through cold asset readiness, synchronized rendering and RGB readback, including
when Kit blocks inside a native call. On expiry the owner aborts the RPC, reaps
the World process tree and raises `TimeoutError`. Process teardown can use the
termination and reaping grace periods described above. Work elsewhere in the
same RPC uses the ordinary RPC deadline.

`VectorEnv.close()` lets an idle worker acknowledge close before Kit teardown.
Close during an active call cancels the call and reaps the worker tree.
Close can be called again after cleanup. The isolated-slot path uses its
existing lifecycle and configuration.

Restore transfers observable pose, velocity and control state.
PhysX solver and contact caches are private to the scene, so exact
contact-rich trajectory parity requires independent verification.

`assets_root()` defaults to the code root, or `ROBODOJO_ASSETS_ROOT` when
set, and always names the directory **containing** `Assets/`.

### Disposable reset candidate render products

`task_config.shared_world_candidate_state_only=true` skips image capture
in the disposable reset candidate. It still constructs and randomizes its
camera prims, runs the standard settling, simulation, rendering and state
observation calls, and exports body state, robot state, camera transforms and
the instruction. With this option the candidate does not check RGB/depth
readiness. Live World cameras, their readiness checks, and the observations
returned to the policy use the configured capture mode. The option defaults
to false.

### Opt-in warm-reset camera reads

For shared-world warm resets, `task_config.shared_world_warm_reset_extra_captures`
may be set to an integer from 0 to 8 (default `0`). With `1`, the first
capture covering a previously initialized reset lane performs two complete
render/read cycles and returns the second. Pending markers are cleared only
after a successful capture of the reset lane. While any such marker is pending,
a peer-only capture also performs the extra reads; terminal-latched lanes are
not overwritten unless they are included in the capture.
Cold-start camera warmup is unchanged. These reads do not explicitly step
physics; nonempty data alone does not prove renderer freshness for every
hardware and workload. This option needs real-scene validation before use.

`task_config.shared_world_capture_extra_reads` (integer 0–8, default `0`)
requests additional complete render/read cycles at **every** capture boundary,
including ordinary step observations and terminal captures, as well as reset.
With `1` the second valid read is returned; existing terminal-latched lanes
remain latched. When both options are set, their maximum applies, not their
sum. Cold-start 64-read warmup is unchanged. This opt-in addresses a measured
one-frame lag but needs hardware- and workload-specific GPU validation;
nonempty data alone is not a general proof of freshness.


### Offline X5 render materials

Set `ROBODOJO_ISAAC_MDL_CACHE` to the local copy of the NVIDIA public Materials
2023.1 `Base/` directory when Kit workers cannot reach the NVIDIA asset service.
The X5 scene references `Metals/Aluminum_Anodized.mdl`,
`Metals/Aluminum_Cast.mdl` and `Plastics/Plastic_ABS.mdl`. Include the three
PNG files referenced by each metal material in its adjacent subdirectory.
The runtime validates these nine paths before scene construction, installs
exact URL mappings through OmniClient and removes them when the World closes.
Leaving the variable unset uses Kit's configured resolver.


### MDL export selection

`task_config.mdl_export_overrides` maps a local MDL file to the exact material
name exported from that file. Use an absolute file path or a path relative to
`ROBODOJO_ASSETS_ROOT`, including the `Assets/` component. Keys refer to the
logical asset path used by the scene, so different files with the same basename
can select different exports. For example, a custom fixture can use
`{"Assets/Material/custom_finish/Finishes.mdl": "BrushedSteel"}`.

A World uses the existing requested name when the module exports it. If the
requested name is missing, scene creation reports the file and visible exports.
Supply an explicit name to select a preset. Kit validates overrides and the
World caches the selection. The worker logs the file SHA256 and selected export.
Keep MDL files and their symlink targets unchanged for the lifetime of the World.
After editing or replacing a file or retargeting a symlink, create a new World
to resolve the exports again.
An explicit selection changes the caller's scene configuration. The published
layouts that specify only a multi-material directory do not establish which
preset to use when their default name is absent.

### Optional mass calibration for derived rigid assets

Use `task_config.rigid_mass_profiles` when loading a derived rigid USDZ that
has been verified against its original package. Each entry identifies the
derived asset used by the scene, the original package and a completed
`verify_conditioned_body_mass.py` **verify** receipt. Relative paths start
at `ROBODOJO_ASSETS_ROOT`. Absolute paths are supported. For example:

```json
{
  "rigid_mass_profiles": {
    "Assets/Object/custom/00001/object.usdz": {
      "source": "/private/pinned/custom/00001/object.usdz",
      "receipt": "/private/verification/custom-00001.json"
    }
  }
}
```

At World construction the runtime verifies both local package SHA256 values
and the receipt's Kit, PhysX and OpenUSD versions. Before PhysX attaches, it
selects a calibration by the body's effective mass, composed scale, native
instancing mode and existing mass-property opinions. It authors the verified
automatic fields on that instance in the current stage. The asset files and
previously authored fields retain their original values. Rotation and
translation can vary. The tested frame uses positive scales and orthogonal
axes with metre and kilogram stage units. Ambiguous or unverified cases
fail during construction. Leave the option unset for ordinary evaluation.

### 使用派生 collider 的质量配置

`VectorEnv` 在启动 worker 前检查所选资产根，`NativeEnv` 在实际进程中启动 Isaac 前复核。若资产树由条件 staging 工具生成，须在 `task_config.rigid_mass_profiles` 中明确填写树登记的完整映射。v1 树采用 `asset-config.json` 中的顶层字段，legacy 树采用当前 task 下的同名字段。每个资产的 source、receipt 及回执 SHA 都需与该树的登记一致。普通官方资产树和单独保存的材质选项可按原有方式使用。

`robodojo_runtime.managed_assets.validate_managed_asset_profiles(root, task_config)` 可供 adapter 在修改本机 planner 配置前执行相同的只读检查。私有条件树应保留配对的 `asset-config.json`、`derived-provenance.json`，并在实际执行命名空间 staging。若两份标记均遗失，目录本身无法区分官方包和派生包，应从已验证的输入重新 staging。
