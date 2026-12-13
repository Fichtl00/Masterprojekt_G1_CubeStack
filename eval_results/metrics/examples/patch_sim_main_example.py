"""Insertion points for unitree_sim_isaaclab/sim_main.py.

This is deliberately small so the existing simulation remains the source of
truth. Insert the marked sections into Fabian's file.
"""

# ---------------------------------------------------------------------------
# 1. Add near the imports
# ---------------------------------------------------------------------------
from group2_eval.config import EvaluationConfig
from group2_eval.integrations import UnitreeIsaacEvaluationHook
from group2_eval.types import Scenario

# ---------------------------------------------------------------------------
# 2. Add after env.sim.reset() and env.reset()
# ---------------------------------------------------------------------------
evaluation_config = EvaluationConfig.load(
    "/absolute/path/Group2_VLA_Evaluation_Framework/configs/unitree_block_stacking.yaml"
)

evaluation_scenarios = [
    Scenario(
        name="baseline",
        seed=1000,
        parameters={
            "instruction": "stack the red, yellow, and green blocks",
        },
    ),
]

evaluation_hook = UnitreeIsaacEvaluationHook(
    env=env,
    config=evaluation_config,
    scenarios=evaluation_scenarios,
    telemetry_shm_name="group2_vla_telemetry",
)

# ---------------------------------------------------------------------------
# 3. Add immediately after the existing controller.step() in the main loop
# ---------------------------------------------------------------------------
evaluation_decision = evaluation_hook.after_step()

if evaluation_decision.done:
    print(
        "[evaluation] "
        f"success={evaluation_decision.success}, "
        f"reason={evaluation_decision.reason}"
    )

    # This reset event is already used by the current simulation project.
    env_cfg.event_manager.trigger("reset_all_self", env)

    # Move to the next seed/episode. Stop after the configured suite.
    if not evaluation_hook.on_environment_reset():
        print("[evaluation] all requested episodes completed")
        controller.stop()

# ---------------------------------------------------------------------------
# 4. Add in the existing cleanup/finally block
# ---------------------------------------------------------------------------
evaluation_hook.close()
