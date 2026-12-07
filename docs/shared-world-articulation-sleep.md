# Shared World Articulation sleep 控制

对于使用 GPU dynamics 且包含不同 Articulation 的 Shared World，可显式设置
`task_config.shared_world_keep_articulations_awake = True`。该选项默认为 `False`，
仅接受布尔值，并要求同时启用 `shared_world`。启用后，在物理场景首次 play 前，
运行时将所有 Articulation root（包括机器人和任务物体）的 USD sleep threshold 设为
`0.0`；不是只修改发生故障的物体。返回的诊断数据包含 root 路径、原始及当前
threshold、GPU dynamics override，以及 reset 和 action chunk 边界的 native sleep
状态采样。

该设置会让这些 Articulation 保持活跃，可能改变接触时序、物理轨迹和 solver
负载。边界采样不能证明每个 physics tick 的状态，也不能证明与原配置物理等价。
它是对具体版本和任务的 workaround，不证明 CUDA 700 的内部根因；需要独立验证
目标任务的轨迹、成功率和速度。

Isaac Sim 5.1、omni.physx 107.3.26 的 checkpoint-80000 验证中，单张 PRO6K、
两个 World × 8 lane、每 lane 48 个 policy decision 的六个任务均完成 rollout，
并通过独立 host verifier；每个 World 的 Error/Fatal 均为零。各任务的成功 episode
分别为 `fill_egg_holder` 0/48、`make_toast` 0/16、`make_toast_random` 0/16、
`press_by_number` 1/48、`store_laptop_and_headphones` 0/48、`swap_blocks` 0/48。
完整 rollout 表示仿真运行结束，并不表示 policy 完成任务。

GPU dynamics 不代表每个碰撞都在 GPU 执行：上述 egg、toast（含 random）和
laptop 的日志出现 GPU-incompatible mesh 以及 CPU collision fallback warning。
Warning 未计作 Error/Fatal，也不能据此宣称所有碰撞均由 GPU 处理。
`store_laptop_and_headphones_random` 的完整 rollout 尚待验证。
