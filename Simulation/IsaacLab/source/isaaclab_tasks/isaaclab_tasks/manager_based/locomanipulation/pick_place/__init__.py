# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""This sub-module contains the functions that are specific to the locomanipulation environments."""

import gymnasium as gym
import os

from . import (
    agents,
    fixed_base_upper_body_ik_g1_env_cfg,
    fixed_base_upper_body_ik_g1_env_cfg_CubeStack,
    fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace,
    fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2,
    fixed_base_upper_body_ik_g1_env_cfg_CubeStack_ParallelGripper,
    fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack,
    locomanipulation_g1_env_cfg,
)

gym.register(
    id="Isaac-PickPlace-Locomanipulation-G1-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": locomanipulation_g1_env_cfg.LocomanipulationG1EnvCfg,
        "robomimic_bc_cfg_entry_point": os.path.join(agents.__path__[0], "robomimic/bc_rnn_low_dim.json"),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": fixed_base_upper_body_ik_g1_env_cfg.FixedBaseUpperBodyIKG1EnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": fixed_base_upper_body_ik_g1_env_cfg_CubeStack.FixedBaseUpperBodyIKG1EnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpace",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace.FixedBaseUpperBodyIKG1EnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.FixedBaseUpperBodyIKG1EnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-ParallelGripper",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            fixed_base_upper_body_ik_g1_env_cfg_CubeStack_ParallelGripper.FixedBaseUpperBodyIKG1EnvCfg
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-1_cube_stack",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.FixedBaseUpperBodyIKG1EnvCfg,
    },
    disable_env_checker=True,
)
