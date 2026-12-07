# Shared World reset readback 实验选项

`task_config.shared_world_verify_reset_state` 默认为 `True`，每次 direct reset
执行完整 readback，与原实现一致。仅对 `shared_world_reset_mode=reset_dr_fast`
可显式设为 `False`，跳过 selected lane 的 `verify_saved_poses` 和 `_verify_state`
读回；`world_topology()` 返回配置和审计模式下的实际检查状态。若启用
`ROBODOJO_WORLD_TOPOLOGY_AUDIT=1`，所有 selected lane 仍会进行完整检查，避免
审计结果声称检查了实际跳过的项目。

关闭 readback 不改变对象选择、写入状态、控制队列、任务状态或 reward 重建；
物理 tick 检查、首次 peer 状态对照，以及出错后拒绝继续使用 World 的规则仍然
生效。它不调用任务的原生全量 `reset()`，仍使用 `reset_task_lanes` 重置并注册
各任务的状态、reward 和 score。任务如新增自定义 reset 字段，需要显式支持
lane 级重置。

关闭 readback 后，restore 的错误可能不会立即被发现，包括冷启动和每次 warm
reset。已有小样本 GPU 固定动作对照，但尚未证明与默认配置完全等价或稳定加速；
训练启用前应针对目标任务验证。

## 首轮 GPU 对照结果

2026-12-07（UTC+8）在单卡 RPBZZZ6 上，使用 `stack_bowls`、2 World × 8 lane、
固定 layout/seed 和历史 policy action tape；本次没有闭环 policy 推理。性能组各有
10 次 warm reset：完整检查的 reset RPC p50/p95 为 344.49/558.09 ms，关闭 readback
为 352.66/538.98 ms。完整组两项 readback 的中位数分别为 1.98 和 4.18 ms；
单次运行的小样本没有证明稳定提速。

补充 full A/A 与 full/lite 中，480/480 条可序列化 reward 状态、公开 state 和
reward 数值及终止标志一致。每相机仅比较 8 帧 RGB；A/A 的 main/left/right MAE
为 0.706/0.522/0.654，full/lite 为 0.793/0.719/0.687（像素范围 0–255）。
这些采样不证明完整图像或物理等价，也不覆盖所有任务和闭环成功率。
[完整对照和证据](https://github.com/gpulost/dexmalharness/blob/195e8e92bbe461ec29365db03c1a5978c154a29d/operations/robodojo-kit-readiness-20261206/reset-readback-ab/RESULTS.md)。

## 后续验证计划

使用指定 PRO6K 队列 `aihcq-qwsdq6rjvse5`，每个 Job 1 GPU、2 World × 8 lane，
依次运行完整检查（`True`）和跳过检查（`False`）。使用同一经 Git commit 固定的
runtime、RLinf 版本、checkpoint-80000、policy 精度和推理 batch、资产、原生任务
episode 上限与 seed。只修改该布尔选项；不能用不同 runtime 版本混作 A/B。使用
独立的私有 stage、唯一作业名和 receipt；提交前重新校验 queue 容量，由统一
控制器串行提交，避免与其他作业竞争同一空闲额度。

如需扩大覆盖，可对 `stack_bowls` 运行固定动作和固定 layout 的两组 World，记录每条 lane
至少 5 次 warm reset。两组均设置 `random=false`，对每条 lane 重复传入相同的
layout index；此路径的 sim seed 与 layout index 相同。每次检查 selected 和 peer
的 robot/rigid/nonrigid、控制目标、任务状态、reward、session、公开状态、原生
success/truncation、物理 tick 和三路图像；保留输入和输出的独立证据。要求完整组
和轻量组动作、layout、seed 顺序一致，先衡量 A/A 重复噪声。另以
`ROBODOJO_WORLD_TOPOLOGY_AUDIT=1` 验证审计模式会强制完整检查，但该模式不用于
计时。选取含 `reset_episode_state` 的 `make_kong` 和包含 garage 字段的
`organize_table` 做任务状态、reward 与 peer 针对性对照，不能只以机器人位置代替。

随后在相同 checkpoint-80000 的闭环 rollout 条件下对照 `stack_bowls`，保留每 lane
48 次 decision、每次最多 50 个 action，独立统计成功 episode、step/s、cold reset
和 hot reset p50/p95。固定动作实验用于对齐输入与检查物理状态；闭环结果只能说明
各自实际运行表现，不能要求随机或物理微差下动作逐帧相同。设置
`ROBODOJO_PERF_TRACE_DIR`，分别记录新增 `world.verify_saved_poses` 和
`world.verify_selected_state` 时间，以及外层 reset/采集时间；每次 reset 后从
`world_topology()` 记录 `verify_reset_state` 和 `verify_reset_state_effective`。
将 trace-on/off 与 A/A 开销分开，
报告样本数、layout 覆盖、每项误差、失败、CPU collision fallback warning 和 GPU
释放证据。验收失败或没有足够 reset 样本时，不能宣布等价或加速。
