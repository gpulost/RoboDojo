from collections.abc import Sequence
from copy import deepcopy
import re
from typing import List

import numpy as np

from env.global_configs import *
from env.seeding import seed_everywhere


class DescManager:
    def __init__(self, num_envs, description_cfg, desc_type, seeds_per_env: List[int] = None):
        self.num_envs = num_envs
        self.description_cfg = description_cfg
        self.desc_type = desc_type
        self.instruction = [[] for _ in range(num_envs)]
        self.templates = [None for _ in range(num_envs)]
        if seeds_per_env is not None:
            self.update_env_seeds(seeds_per_env)
        else:
            self._seeds_per_env = None

    def update_env_seeds(self, seeds: Sequence[int] | None):
        """Update per-environment seed list."""
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list

    def _set_env_seed(self, env_id: int):
        if self._seeds_per_env is None:
            return
        if env_id >= len(self._seeds_per_env):
            raise IndexError(f"Requested env_id {env_id} exceeds configured seeds (len={len(self._seeds_per_env)}).")
        seed_everywhere(self._seeds_per_env[env_id])

    def initialize(self, env, *, defer_templates=False):
        self.env = env
        self.layout_manager = env.scene_manager.layout_manager

        if not defer_templates and hasattr(self.env, "gen_instruction"):
            for env_idx in range(self.num_envs):
                self.templates[env_idx] = self.env.gen_instruction(env_idx=env_idx)
                self.get_random_description(env_idx=env_idx)

    def reset(self):
        self.instruction = [[] for _ in range(self.num_envs)]
        for env_idx in range(self.num_envs):
            self.get_random_description(env_idx=env_idx)

    def reset_selected(self, env_idx_list):
        indices = list(env_idx_list)
        if len(set(indices)) != len(indices) or any(i < 0 or i >= self.num_envs for i in indices):
            raise IndexError("invalid or duplicate lane index")
        for env_idx in indices:
            self.instruction[env_idx] = []
            self.get_random_description(env_idx=env_idx)

    def get_one_description_for(self, env_idx, *, local_rng=None):
        if not 0 <= env_idx < self.num_envs:
            raise IndexError("invalid lane index")
        if not self.instruction[env_idx]:
            return ""
        if local_rng is None:
            self._set_env_seed(env_idx)
            local_rng = np.random
        return local_rng.choice(self.instruction[env_idx])

    def get_random_description(self, env_idx, *, local_rng=None):
        if self.templates[env_idx] is None:
            return
        if local_rng is None:
            self._set_env_seed(env_idx)
            local_rng = np.random
        target_num = self.description_cfg.get(self.desc_type, 1)
        try_num = 0
        templates = deepcopy(self.templates[env_idx])
        while len(self.instruction[env_idx]) < target_num:
            selected_template = local_rng.choice(templates)
            to_replace_key_list = re.findall(r"<([^<>]+)>", selected_template)
            to_replace_template = selected_template.copy()
            for label in to_replace_key_list:
                description = self.layout_manager.get_label_descriptions(label=label, env_idx=env_idx)
                if len(description) > 0:
                    selected_replace_description = local_rng.choice(description)
                    to_replace_template = to_replace_template.replace(f"<{label}>", str(selected_replace_description))

            if to_replace_template not in self.instruction[env_idx]:
                self.instruction[env_idx].append(to_replace_template)
            else:
                try_num += 1
                if try_num > 100:
                    break

    def get_one_description(self):
        return [self.get_one_description_for(env_idx) for env_idx in range(self.num_envs)]
