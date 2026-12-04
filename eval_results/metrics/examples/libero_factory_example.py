"""Example factory for actual LIBERO evaluation.

Use this only with a policy checkpoint compatible with LIBERO's observation and
7-dimensional action space. A Unitree G1 Dex3 checkpoint is not automatically
compatible with LIBERO.
"""
from __future__ import annotations

import os
from pathlib import Path

from group2_eval.adapters import CallablePolicyAdapter, LiberoEnvironmentAdapter, common_libero_observation_converter
from group2_eval.config import EvaluationConfig
from group2_eval.types import Scenario


def load_compatible_libero_policy():
    """Return a callable: Observation -> action or action chunk.

    Replace this placeholder with the existing UnifoLM-LIBERO model loader.
    The callable must return an action of the exact dimension expected by the
    selected LIBERO environment.
    """
    raise NotImplementedError("Load the compatible UnifoLM-LIBERO checkpoint here.")


def create_bundle():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite_name = "libero_object"
    task_id = 0
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    bddl_file = os.path.join(
        get_libero_path("bddl_files"),
        task.problem_folder,
        task.bddl_file,
    )
    raw_env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=256,
        camera_widths=256,
    )

    env = LiberoEnvironmentAdapter(
        env=raw_env,
        task_name=f"{suite_name}:{task.name}",
        instruction=task.language,
        observation_converter=common_libero_observation_converter,
        initial_states=initial_states,
    )
    policy = CallablePolicyAdapter(
        predict_fn=load_compatible_libero_policy(),
        model_name="UnifoLM-LIBERO",
        chunk_execution="first",
    )

    # One rollout for each official fixed initial state selected here.
    number_of_rollouts = min(20, len(initial_states))
    scenarios = [
        Scenario(
            name=f"{suite_name}_task_{task_id}",
            seed=0,
            parameters={"init_state_id": index},
        )
        for index in range(number_of_rollouts)
    ]
    config = EvaluationConfig(
        model_name=policy.model_name,
        task_name=env.task_name,
        control_hz=20.0,
        max_steps=280,
        episodes_per_scenario=1,
        output_dir="outputs/libero_object_task_0",
    )
    return env, policy, scenarios, config
