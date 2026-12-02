import isaaclab.envs.direct_rl_env as direct_rl_env
from isaaclab.envs.direct_rl_env import DirectRLEnv

from robodojo_runtime.headless_viewport import headless_viewport_controller
from robodojo_runtime.startup_deep_profile import trace_simulator_startup


class CustomDirectRLEnv(DirectRLEnv):
    def __init__(self, *args, **kwargs):
        # DirectRLEnv treats headless RTX sensors as viewport rendering. The
        # interactive viewport controller is unrelated to sensor products.
        with headless_viewport_controller(direct_rl_env), trace_simulator_startup():
            super().__init__(*args, **kwargs)

    def sim_step(self, render: bool = True):
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if (
                self.cfg.sim.render_interval > 0
                and self._sim_step_counter % self.cfg.sim.render_interval == 0
                and is_rendering
                and render
            ):
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        return self.extras
